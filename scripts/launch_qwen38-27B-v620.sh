#!/usr/bin/env bash
set -euo pipefail

TREE="<OLD_TREE>"

PROFILE="$(basename "$0")"

case "$PROFILE" in
    launch_qwen38-27B-v620.sh)
        RUN="$TREE/run_qwen38-27B-v620.sh"
        LOG="$TREE/qwen38-27B-v620.log"
        PIDFILE="$TREE/qwen38-27B-v620.pid"
        ;;

    launch_qwen38-27B-W6800X-Duo.sh)
        RUN="$TREE/run_qwen38-27B-W6800X-Duo.sh"
        LOG="$TREE/qwen38-27B-W6800X-Duo.log"
        PIDFILE="$TREE/qwen38-27B-W6800X-Duo.pid"
        ;;

    *)
        echo "ERROR: unknown launcher profile:"
        echo "  $PROFILE"
        exit 1
        ;;
esac

[[ -x "$RUN" ]] || {
    echo "ERROR: run script missing or not executable:"
    echo "  $RUN"
    exit 1
}

###############################################################################
# Refuse to accidentally launch a second copy.
###############################################################################

if [[ -f "$PIDFILE" ]]; then
    OLD_PID="$(cat "$PIDFILE" 2>/dev/null || true)"

    if [[ -n "${OLD_PID:-}" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo
        echo "ERROR: server already appears to be running."
        echo "PID: $OLD_PID"
        echo
        echo "Use:"
        echo "  $TREE/kill_vllm-python.sh"
        exit 1
    fi

    rm -f "$PIDFILE"
fi

if ss -ltn 2>/dev/null | grep -qE '[:.]8000[[:space:]]'; then
    echo
    echo "ERROR: TCP port 8000 is already in use."
    echo
    echo "Use:"
    echo "  $TREE/kill_vllm-python.sh"
    exit 1
fi

###############################################################################
# Launch
###############################################################################

rm -f "$LOG"

nohup "$RUN" \
    > "$LOG" 2>&1 \
    < /dev/null &

PID=$!
echo "$PID" > "$PIDFILE"

echo
echo "================================================================"
echo " vLLM LAUNCHED"
echo "================================================================"
echo "Run: $RUN"
echo "PID: $PID"
echo "Log: $LOG"
echo "================================================================"
echo

###############################################################################
# Follow log.
#
# Ctrl-C stops only tail. vLLM continues running under nohup.
# --pid exits automatically if vLLM itself exits.
###############################################################################

tail --pid="$PID" -n +1 -f "$LOG"
