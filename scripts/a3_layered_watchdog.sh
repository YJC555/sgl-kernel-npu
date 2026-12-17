#!/usr/bin/env bash
#==============================================================================
# A3 分层通信测试进程守护脚本 (a3_layered_watchdog.sh)
#
# 功能:
#   1. 周期性 SSH 检查 61.47.19.68 / 61.47.19.69 两个节点上是否还有
#      test_internode_a3.py 进程存活。
#   2. 仅当两个节点都【确认无进程】时, 才在双节点同时拉起分层测试。
#      任何情况下都不 kill 任何进程(包括其他用户/残留进程)。
#
# 用法:
#   bash a3_layered_watchdog.sh              # 前台循环运行
#   bash a3_layered_watchdog.sh --check-once # 只检查一次并退出(调试用)
#
# 前置条件:
#   - 本机(或任一能连通两节点的机器)可免密 ssh 到两节点;
#   - 两节点上仓库路径一致: /home/<user>/sgl-kernel-npu
#==============================================================================
set -u

#---------------------------- 可调配置 ----------------------------#
REMOTE_USER="${REMOTE_USER:-y30087893}"                # 远端用户名
REMOTE_DIR="/home/${REMOTE_USER}/sgl-kernel-npu"       # 远端仓库路径
SSH_KEY="${SSH_KEY:-}"                                 # 私钥: 例如 "-i ~/.ssh/id_rsa" 留空用默认
NODES=("61.47.19.68" "61.47.19.69")                    # 节点 IP (主节点在前)
RANK0_IP="${RANK0_IP:-61.47.19.68}"                    # 主节点 IP (RANK0)
NUM_TOKENS="${NUM_TOKENS:-64}"                         # 测试 token 数 (= maxBs)
HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-2048}"                 # 分层窗口大小 (MiB)
NIC_IFNAME="${NIC_IFNAME:-enp196s0f0}"                 # RDMA/HCCL 网卡
PROC_PATTERN='[t]est_internode_a3.py'                  # 进程匹配(方括号防自匹配)
CHECK_INTERVAL="${CHECK_INTERVAL:-30}"                 # 检查周期(秒)
COOLDOWN_AFTER_LAUNCH="${COOLDOWN_AFTER_LAUNCH:-120}"  # 拉起后冷却(秒)
LOG_DIR="${REMOTE_DIR}/tests/python/deepep/logs"       # 远端日志目录
#------------------------------------------------------------------#

SSH_BASE="ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no -o BatchMode=yes ${SSH_KEY}"

ts() { date '+%F %T'; }

# 检查某节点是否有测试进程存活。返回 0=有 1=无(确认) 2=SSH不可达(未知)
# 通过变量 $_out 返回远端 pgrep 到的 pid 列表(若有)
check_node() {
    local ip="$1"
    local out
    if ! out=$(${SSH_BASE} "${REMOTE_USER}@${ip}" \
        "pgrep -f '${PROC_PATTERN}' 2>/dev/null | tr '\n' ' '"); then
        return 2                      # SSH 失败: 节点不可达, 状态未知
    fi
    if [ -n "$out" ]; then
        _out="$out"
        return 0
    fi
    return 1                          # 确认无进程
}

# 在指定节点拉起分层测试 (nohup 后台, 输出到独立 watchdog 日志)
# 注意: 不做任何 kill, 只负责拉起
launch_node() {
    local ip="$1" rank="$2" superpod="$3"
    local stamp wlog
    stamp="$(date +%Y%m%d_%H%M%S)"
    wlog="${LOG_DIR}/a3_watchdog_node${rank}_${stamp}.log"
    echo "[$(ts)] 拉起节点 ${ip} (RANK=${rank}, SUPERPOD=${superpod}) -> ${wlog}"
    ${SSH_BASE} "${REMOTE_USER}@${ip}" \
        "cd ${REMOTE_DIR} && nohup env HCCL_SOCKET_IFNAME=${NIC_IFNAME} RANK=${rank} RANK0_IP=${RANK0_IP} NUM_TOKENS=${NUM_TOKENS} HCCL_BUFFSIZE=${HCCL_BUFFSIZE} HCCL_LOGIC_SUPERPOD_ID=${superpod} HCCL_OP_EXPANSION_MODE=AIV ./scripts/run_a3_layered.sh > ${wlog} 2>&1 &" >/dev/null 2>&1
}

# 双节点同时拉起 (不 kill 任何现有进程)
relaunch_both() {
    echo "[$(ts)] ===== 双节点同时拉起分层测试 (不 kill 任何进程) ====="
    launch_node "${NODES[0]}" 0 0
    sleep 5                                # 主节点先起, 从节点后起
    launch_node "${NODES[1]}" 1 1
    echo "[$(ts)] 已发起, 进入 ${COOLDOWN_AFTER_LAUNCH}s 冷却期"
    sleep "${COOLDOWN_AFTER_LAUNCH}"
}

check_once() {
    local s0 s1 out0 out1
    _out=""; check_node "${NODES[0]}"; s0=$?; out0="$_out"
    _out=""; check_node "${NODES[1]}"; s1=$?; out1="$_out"

    echo "[$(ts)] 节点0 ${NODES[0]}: $(state_desc $s0 "$out0")"
    echo "[$(ts)] 节点1 ${NODES[1]}: $(state_desc $s1 "$out1")"

    if [ $s0 -eq 0 ] && [ $s1 -eq 0 ]; then
        echo "[$(ts)] 两节点均正常"
        return 0
    fi
    if [ $s0 -eq 1 ] && [ $s1 -eq 1 ]; then
        echo "[$(ts)] 两节点均确认无进程 -> 需要双节点拉起"
        return 1
    fi
    echo "[$(ts)] 状态不一致或节点不可达, 不执行动作(不 kill 任何进程)"
    return 2
}

state_desc() { case "$1" in 0) echo "运行中 pid=[$2]";; 1) echo "无进程";; 2) echo "SSH不可达";; esac; }

main() {
    if [ "${1:-}" = "--check-once" ]; then
        check_once
        exit $?
    fi

    echo "[$(ts)] A3 分层通信守护脚本启动: 节点 ${NODES[0]} / ${NODES[1]}"
    echo "[$(ts)] 检查周期=${CHECK_INTERVAL}s  冷却=${COOLDOWN_AFTER_LAUNCH}s  NUM_TOKENS=${NUM_TOKENS} HCCL_BUFFSIZE=${HCCL_BUFFSIZE}"
    echo "-------------------------------------------------------------"

    while true; do
        local s0 s1
        _out=""; check_node "${NODES[0]}"; s0=$?
        _out=""; check_node "${NODES[1]}"; s1=$?

        if [ $s0 -eq 0 ] && [ $s1 -eq 0 ]; then
            echo "[$(ts)] 两节点均正常, ${CHECK_INTERVAL}s 后再查"
        elif [ $s0 -eq 1 ] && [ $s1 -eq 1 ]; then
            echo "[$(ts)] 两节点均确认无进程, 双节点拉起"
            relaunch_both
        else
            echo "[$(ts)] 状态不一致或不可达(node0=$(state_desc $s0 "") node1=$(state_desc $s1 "")) → 不动作, 不 kill 任何进程, ${CHECK_INTERVAL}s 后再查"
        fi
        sleep "${CHECK_INTERVAL}"
    done
}

main "$@"
