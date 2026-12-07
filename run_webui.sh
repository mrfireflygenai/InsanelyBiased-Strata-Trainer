#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "[run_webui] Error: Python interpreter (python3/python) not found on PATH." >&2
  exit 1
fi

# Determine requested port (default 7860) and collect passthrough args without duplicating --port
PORT=7860
HOST="127.0.0.1"
HAS_PORT_ARG=0
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      if [[ $# -lt 2 ]]; then
        echo "[run_webui] Error: --port requires a value." >&2
        exit 1
      fi
      PORT="$2"
      HAS_PORT_ARG=1
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      HAS_PORT_ARG=1
      shift
      ;;
    --host)
      if [[ $# -ge 2 ]]; then
        HOST="$2"
        PASS_ARGS+=("$1" "$2")
        shift 2
      else
        PASS_ARGS+=("$1")
        shift
      fi
      ;;
    --host=*)
      HOST="${1#*=}"
      PASS_ARGS+=("$1")
      shift
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

is_port_free() {
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.settimeout(0.3)
    in_use = (s.connect_ex((host, port)) == 0)
finally:
    s.close()
sys.exit(1 if in_use else 0)
PY
}

ORIG_PORT="$PORT"
MAX_SCAN=50
SCANNED=0
while ! is_port_free "$HOST" "$PORT"; do
  if [[ $SCANNED -eq 0 ]]; then
    echo "[run_webui] Warning: port $PORT on $HOST is already in use, scanning for the next free port..."
  fi
  PORT=$((PORT + 1))
  SCANNED=$((SCANNED + 1))
  if [[ $SCANNED -ge $MAX_SCAN ]]; then
    echo "[run_webui] Error: could not find a free port in range $ORIG_PORT..$PORT." >&2
    exit 1
  fi
done

if [[ "$PORT" != "$ORIG_PORT" ]]; then
  echo "[run_webui] Selected free port: $PORT (instead of occupied $ORIG_PORT)"
fi

trap 'kill $(jobs -p) 2>/dev/null; wait 2>/dev/null; exit' SIGINT SIGTERM EXIT

if [[ $HAS_PORT_ARG -eq 1 || "$PORT" != "7860" ]]; then
  "$PYTHON_BIN" webui.py --port "$PORT" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"} &
else
  "$PYTHON_BIN" webui.py ${PASS_ARGS[@]+"${PASS_ARGS[@]}"} &
fi

wait $!
