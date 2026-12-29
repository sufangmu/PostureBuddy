#!/usr/bin/env bash
# 一键启动/停止本地监控与管理界面。
# 访问口令只从 POSTUREBUDDY_WEB_PASSWORD 或 data/web-access-code.txt 读取，
# 不会输出到终端、日志或命令行参数。
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR" || exit 1

DATA_DIR="${POSTUREBUDDY_DATA_DIR:-$ROOT_DIR/data}"
PID_FILE="$DATA_DIR/monitor.pid"
LOG_FILE="$DATA_DIR/monitor.log"
ACCESS_FILE="$DATA_DIR/web-access-code.txt"
HOST="${POSTUREBUDDY_WEB_HOST:-0.0.0.0}"
PORT="${POSTUREBUDDY_WEB_PORT:-8765}"
mkdir -p "$DATA_DIR"

find_python() {
  if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    printf '%s\n' "$ROOT_DIR/.venv/bin/python"
  else
    command -v python3 2>/dev/null || true
  fi
}

read_pid() {
  if [ -f "$PID_FILE" ]; then
    tr -dc '0-9' < "$PID_FILE" | head -c 16
  fi
}

pid_alive() {
  [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null
}

print_urls() {
  echo "本机访问：http://127.0.0.1:${PORT}/"
  if [ "$HOST" = "0.0.0.0" ] || [ "$HOST" = "::" ] || [ "$HOST" = "" ]; then
    local ip
    ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    if [ -n "$ip" ]; then
      echo "局域网访问：http://${ip}:${PORT}/"
    fi
  fi
  echo "登录口令保存在 ${ACCESS_FILE} 或环境变量 POSTUREBUDDY_WEB_PASSWORD（不会打印到这里）。"
}

ensure_password_env() {
  if [ -n "${POSTUREBUDDY_WEB_PASSWORD:-}" ]; then
    export POSTUREBUDDY_WEB_PASSWORD
    return 0
  fi
  if [ -s "$ACCESS_FILE" ]; then
    POSTUREBUDDY_WEB_PASSWORD="$(tr -d '\r\n' < "$ACCESS_FILE")"
    export POSTUREBUDDY_WEB_PASSWORD
    return 0
  fi
  local py
  py="$(find_python)"
  if [ -z "$py" ]; then
    echo "找不到 Python，无法生成访问口令。" >&2
    return 1
  fi
  (
    umask 077
    POSTUREBUDDY_WEB_PASSWORD="$("$py" - <<'PY'
import secrets

alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
print("".join(secrets.choice(alphabet) for _ in range(8)))
PY
)"
    printf '%s\n' "$POSTUREBUDDY_WEB_PASSWORD" > "$ACCESS_FILE"
    chmod 600 "$ACCESS_FILE"
  )
  POSTUREBUDDY_WEB_PASSWORD="$(tr -d '\r\n' < "$ACCESS_FILE")"
  export POSTUREBUDDY_WEB_PASSWORD
  return 0
}

start_service() {
  local pid
  pid="$(read_pid)"
  if pid_alive "$pid"; then
    echo "服务已在运行（PID ${pid}），无需重复启动。"
    print_urls
    return 0
  fi
  rm -f "$PID_FILE"

  local py
  py="$(find_python)"
  if [ -z "$py" ]; then
    echo "找不到 Python；请先创建 .venv 虚拟环境并安装依赖。" >&2
    return 1
  fi
  ensure_password_env || return 1

  local -a cmd
  if [ -x "$ROOT_DIR/.venv/bin/posturebuddy" ]; then
    cmd=("$ROOT_DIR/.venv/bin/posturebuddy")
  else
    cmd=("$py" "-m" "posturebuddy")
    export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
  fi

  if command -v setsid >/dev/null 2>&1; then
    nohup setsid "${cmd[@]}" run --web-host "$HOST" --web-port "$PORT" >> "$LOG_FILE" 2>&1 < /dev/null &
  else
    nohup "${cmd[@]}" run --web-host "$HOST" --web-port "$PORT" >> "$LOG_FILE" 2>&1 < /dev/null &
  fi
  local new_pid=$!
  printf '%s\n' "$new_pid" > "$PID_FILE"
  sleep 1.5
  if pid_alive "$new_pid"; then
    echo "已启动（PID ${new_pid}）。日志：${LOG_FILE}"
    print_urls
    return 0
  fi
  echo "启动失败，请查看日志：${LOG_FILE}" >&2
  rm -f "$PID_FILE"
  return 1
}

stop_service() {
  local pid
  pid="$(read_pid)"
  if [ -z "$pid" ]; then
    echo "未找到 ${PID_FILE}，服务可能未运行。"
    rm -f "$PID_FILE"
    return 0
  fi
  if ! pid_alive "$pid"; then
    echo "进程 ${pid} 不存在，清理旧 PID 文件。"
    rm -f "$PID_FILE"
    return 0
  fi
  echo "正在停止 PID ${pid}…"
  kill "$pid" 2>/dev/null || true
  local i
  for i in $(seq 1 50); do
    if ! pid_alive "$pid"; then
      break
    fi
    sleep 0.2
  done
  if pid_alive "$pid"; then
    echo "进程 ${pid} 仍在退出中，请稍后重试。" >&2
    return 1
  fi
  rm -f "$PID_FILE"
  echo "已停止。"
}

show_status() {
  local pid
  pid="$(read_pid)"
  if pid_alive "$pid"; then
    echo "运行中（PID ${pid}）。日志：${LOG_FILE}"
    print_urls
    return 0
  fi
  echo "未运行。"
  return 1
}

case "${1:-start}" in
  start)
    start_service
    ;;
  stop)
    stop_service
    ;;
  restart)
    stop_service && start_service
    ;;
  status)
    show_status
    ;;
  *)
    echo "用法：$0 [start|stop|restart|status]" >&2
    exit 2
    ;;
esac
