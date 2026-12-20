#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

stop_pid_file() {
    local name="$1" file="$2" keyword="$3"
    if [[ ! -f "$file" ]]; then
        return 0
    fi
    local pid
    pid="$(cat "$file" 2>/dev/null || true)"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
        local cmdline=""
        if [[ -r "/proc/$pid/cmdline" ]]; then
            cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
        fi
        if [[ -n "$cmdline" && "$cmdline" != *"$keyword"* ]]; then
            echo "跳过 $name：PID $pid 已不是预期进程"
        else
            echo "停止 $name（PID $pid）..."
            kill "$pid" 2>/dev/null || true
            local i
            for i in $(seq 1 15); do
                kill -0 "$pid" 2>/dev/null || break
                sleep 1
            done
            if kill -0 "$pid" 2>/dev/null; then
                echo "$name未在 15 秒内退出，强制停止"
                kill -9 "$pid" 2>/dev/null || true
            fi
        fi
    fi
    rm -f "$file"
}

stop_pid_file "网页服务" "$ROOT/var/run/web.pid" "uvicorn"
stop_pid_file "模型服务" "$ROOT/var/run/vllm.pid" "vllm"
echo "已执行停止。"
