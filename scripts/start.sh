#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
VLLM_BIN="${VLLM_BIN:-/opt/conda/envs/conda_env/bin/vllm}"
MODEL_PATH="${MODEL_PATH:-/mnt/storage/models/Qwen3-8B-mixed-os}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MODEL_PROVIDER="${MODEL_PROVIDER:-exp029}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-18791}"
EXP029_BASE_URL="${EXP029_BASE_URL:-http://${VLLM_HOST}:${VLLM_PORT}/v1}"
DATABASE_PATH="${DATABASE_PATH:-$ROOT/var/companion.sqlite3}"
MODEL_TIMEOUT_SECONDS="${MODEL_TIMEOUT_SECONDS:-45}"
MEMORY_EXTRACTION_ENABLED="${MEMORY_EXTRACTION_ENABLED:-1}"

BACKGROUND=0
if [[ "${1:-}" == "-d" || "${1:-}" == "--background" ]]; then
    BACKGROUND=1
elif [[ $# -gt 0 && "${1:-}" != "--foreground" ]]; then
    echo "用法: $0 [-d|--background]" >&2
    exit 2
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "错误: 找不到 Python 虚拟环境 $PYTHON" >&2
    exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
    echo "错误: 需要 curl 检查服务状态" >&2
    exit 1
fi

mkdir -p "$ROOT/var/logs" "$ROOT/var/run"
VLLM_LOG="$ROOT/var/logs/vllm.log"
WEB_LOG="$ROOT/var/logs/web.log"
VLLM_PID_FILE="$ROOT/var/run/vllm.pid"
WEB_PID_FILE="$ROOT/var/run/web.pid"
WEB_HEALTH_URL="http://127.0.0.1:${PORT}"

start_detached() {
    local logfile="$1" pidfile="$2"
    shift 2
    rm -f "$pidfile"
    setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$pidfile" "$@" \
        >"$logfile" 2>&1 </dev/null &
    local launcher=$!
    local i
    for ((i = 0; i < 30; i++)); do
        [[ -s "$pidfile" ]] && break
        sleep 0.1
    done
    if [[ -s "$pidfile" ]]; then
        cat "$pidfile"
    else
        echo "$launcher"
    fi
}

wait_http() {
    local url="$1" name="$2" seconds="$3" pid="${4:-}"
    local i
    for ((i = 0; i < seconds; i++)); do
        if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
            return 0
        fi
        if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
            echo "错误: ${name}进程已提前退出" >&2
            return 1
        fi
        sleep 1
    done
    echo "错误: 等待${name}就绪超时（${seconds}s）" >&2
    return 1
}

print_web_urls() {
    local label="$1"
    echo "${label}："
    echo "  本机浏览器打开： http://127.0.0.1:${PORT}"
    if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
        local ip found=0
        for ip in $(hostname -I 2>/dev/null || true); do
            if [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ && "$ip" != 127.* ]]; then
                echo "  同一局域网的其他电脑打开： http://${ip}:${PORT}"
                found=1
            fi
        done
        if [[ "$found" -eq 0 ]]; then
            echo "  其他电脑请使用本机局域网 IP 加端口 ${PORT} 访问"
        fi
        echo "  提示：另一台电脑需与本机处于同一局域网或手机热点；打不开时请检查防火墙是否放行 ${PORT} 端口。"
    elif [[ "$HOST" == "127.0.0.1" || "$HOST" == "localhost" ]]; then
        echo "  当前仅监听本机（HOST=${HOST}），其他电脑无法访问。"
    else
        echo "  其他电脑打开： http://${HOST}:${PORT}"
    fi
}

MODEL_PID=""
WEB_PID=""
STARTED_MODEL=0

stop_started_model() {
    if [[ "$STARTED_MODEL" -eq 1 && -n "$MODEL_PID" ]] && kill -0 "$MODEL_PID" 2>/dev/null; then
        kill "$MODEL_PID" 2>/dev/null || true
        wait "$MODEL_PID" 2>/dev/null || true
    fi
    if [[ "$STARTED_MODEL" -eq 1 ]]; then
        rm -f "$VLLM_PID_FILE"
    fi
}

stop_started_web() {
    if [[ -n "$WEB_PID" ]] && kill -0 "$WEB_PID" 2>/dev/null; then
        kill "$WEB_PID" 2>/dev/null || true
        wait "$WEB_PID" 2>/dev/null || true
    fi
    rm -f "$WEB_PID_FILE"
}

if curl -fsS --max-time 2 "$WEB_HEALTH_URL/api/health" >/dev/null 2>&1; then
    echo "网页服务已经在 http://127.0.0.1:${PORT} 运行。如需重启，请先执行 ./scripts/stop.sh" >&2
    exit 1
fi

if [[ "$MODEL_PROVIDER" == "exp029" ]]; then
    if ! curl -fsS --max-time 2 "$EXP029_BASE_URL/models" >/dev/null 2>&1; then
        if [[ "$EXP029_BASE_URL" != "http://${VLLM_HOST}:${VLLM_PORT}/v1" && \
              "$EXP029_BASE_URL" != "http://localhost:${VLLM_PORT}/v1" ]]; then
            echo "错误: 无法连接外部模型服务 $EXP029_BASE_URL" >&2
            exit 1
        fi
        if [[ ! -x "$VLLM_BIN" ]]; then
            echo "错误: 找不到 vLLM 可执行文件 $VLLM_BIN" >&2
            exit 1
        fi
        if [[ ! -d "$MODEL_PATH" ]]; then
            echo "错误: 找不到模型目录 $MODEL_PATH" >&2
            exit 1
        fi
        echo "启动本地 EXP-029 模型服务（端口 ${VLLM_PORT}）..."
        MODEL_PID="$(start_detached "$VLLM_LOG" "$VLLM_PID_FILE" \
            env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
            "$VLLM_BIN" serve "$MODEL_PATH" \
            --host "$VLLM_HOST" --port "$VLLM_PORT" --served-model-name exp029 \
            --dtype bfloat16 --max-model-len 8192 --max-num-seqs 16 \
            --gpu-memory-utilization 0.88 --enforce-eager)"
        STARTED_MODEL=1
        if ! wait_http "$EXP029_BASE_URL/models" "模型服务" 180 "$MODEL_PID"; then
            tail -n 30 "$VLLM_LOG" >&2 || true
            stop_started_model
            exit 1
        fi
    else
        echo "检测到模型服务已运行，复用 ${EXP029_BASE_URL}"
    fi
else
    echo "模型提供方为 ${MODEL_PROVIDER}，不启动本地 EXP-029 模型服务"
fi

web_env=(
    env
    "MODEL_PROVIDER=$MODEL_PROVIDER"
    "EXP029_BASE_URL=$EXP029_BASE_URL"
    "DATABASE_PATH=$DATABASE_PATH"
    "MODEL_TIMEOUT_SECONDS=$MODEL_TIMEOUT_SECONDS"
    "MEMORY_EXTRACTION_ENABLED=$MEMORY_EXTRACTION_ENABLED"
    "ALLOWED_HOSTS=${ALLOWED_HOSTS:-*}"
)

if [[ "$BACKGROUND" -eq 1 ]]; then
    echo "后台启动网页服务（端口 ${PORT}）..."
    WEB_PID="$(start_detached "$WEB_LOG" "$WEB_PID_FILE" \
        "${web_env[@]}" "$PYTHON" -m uvicorn app.main:app --host "$HOST" --port "$PORT")"
    if ! wait_http "$WEB_HEALTH_URL/api/health" "网页服务" 45 "$WEB_PID"; then
        tail -n 30 "$WEB_LOG" >&2 || true
        stop_started_web
        stop_started_model
        exit 1
    fi
    print_web_urls "服务已启动"
    echo "模型提供方：$MODEL_PROVIDER；正式库：$DATABASE_PATH"
    echo "日志：$VLLM_LOG ，$WEB_LOG"
else
    cleanup() {
        local status=$?
        trap - EXIT INT TERM
        stop_started_web
        stop_started_model
        exit "$status"
    }
    trap cleanup EXIT INT TERM
    "${web_env[@]}" "$PYTHON" -m uvicorn app.main:app --host "$HOST" --port "$PORT" &
    WEB_PID=$!
    echo "$WEB_PID" > "$WEB_PID_FILE"
    if ! wait_http "$WEB_HEALTH_URL/api/health" "网页服务" 45 "$WEB_PID"; then
        exit 1
    fi
    print_web_urls "服务已启动（按 Ctrl+C 停止本次启动的服务）"
    echo "模型提供方：$MODEL_PROVIDER；正式库：$DATABASE_PATH"
    wait "$WEB_PID"
fi
