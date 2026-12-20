#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

stop_pid() {
    local name="$1" pid="$2" keyword="$3"
    if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    local cmdline=""
    if [[ -r "/proc/$pid/cmdline" ]]; then
        cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    fi
    if [[ -n "$cmdline" && "$cmdline" != *"$keyword"* ]]; then
        echo "跳过 $name：PID $pid 已不是预期进程"
        return 0
    fi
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
}

stop_pid_file() {
    local name="$1" file="$2" keyword="$3"
    if [[ -f "$file" ]]; then
        local pid
        pid="$(cat "$file" 2>/dev/null || true)"
        stop_pid "$name" "$pid" "$keyword"
        rm -f "$file"
    fi
}

# 兼容之前手动启动、没有 PID 文件的进程：只处理工作目录属于本项目且命令行匹配的进程
stop_project_orphans() {
    local name="$1" keyword="$2"
    local dir pid cwd cmdline
    for dir in /proc/[0-9]*; do
        [[ -d "$dir" ]] || continue
        pid="${dir#/proc/}"
        [[ -r "$dir/cmdline" ]] || continue
        cwd="$(readlink "$dir/cwd" 2>/dev/null || true)"
        [[ "$cwd" == "$ROOT" ]] || continue
        cmdline="$(tr '\0' ' ' < "$dir/cmdline" 2>/dev/null || true)"
        if [[ "$cmdline" == *"$keyword"* ]]; then
            stop_pid "$name" "$pid" "$keyword"
        fi
    done
}

stop_pid_file "网页服务" "$ROOT/var/run/web.pid" "uvicorn"
stop_project_orphans "网页服务" "uvicorn app.main:app"
stop_pid_file "模型服务" "$ROOT/var/run/vllm.pid" "vllm"
stop_project_orphans "模型服务" "vllm serve"
echo "已执行停止。"
