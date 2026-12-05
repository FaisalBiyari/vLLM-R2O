#!/usr/bin/env bash
set +e
ulimit -c 0

TREE="<OLD_TREE>"
VENV="<VENV>"

echo
echo "================================================================"
echo " vLLM / ROCm GPU CLEANUP"
echo "================================================================"

###############################################################################
# Recursively collect a process and all of its children.
###############################################################################

collect_tree() {
    local root="$1"
    local child

    for child in $(pgrep -P "$root" 2>/dev/null); do
        collect_tree "$child"
    done

    echo "$root"
}

stop_tree() {
    local root="$1"
    local pids

    if ! kill -0 "$root" 2>/dev/null; then
        return
    fi

    pids="$(collect_tree "$root" | sort -u)"

    echo
    echo "Stopping process tree rooted at PID $root:"
    ps -o pid,ppid,stat,etime,args -p $(echo "$pids" | tr '\n' ' ') 2>/dev/null || true

    # Children first, root last.
    while read -r pid; do
        [[ -n "$pid" ]] || continue
        [[ "$pid" == "$$" ]] && continue
        [[ "$pid" == "$PPID" ]] && continue
        kill -TERM "$pid" 2>/dev/null || true
    done <<< "$pids"

    sleep 2

    while read -r pid; do
        [[ -n "$pid" ]] || continue
        [[ "$pid" == "$$" ]] && continue
        [[ "$pid" == "$PPID" ]] && continue

        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done <<< "$pids"
}

###############################################################################
# 1. Stop servers recorded in PID files.
###############################################################################

echo
echo "----------------------------------------------------------------"
echo " 1. PID FILE SERVERS"
echo "----------------------------------------------------------------"

PIDFILES=(
    "$TREE/qwen38-27B-v620.pid"
    "$TREE/qwen38-27B-W6800X-Duo.pid"

    # Older names retained for cleanup compatibility.
    "$TREE/qwen38-27B-v620-2.pid"
    "$TREE/qwen38-27B-vllm.pid"
)

for PIDFILE in "${PIDFILES[@]}"; do
    [[ -f "$PIDFILE" ]] || continue

    PID="$(cat "$PIDFILE" 2>/dev/null || true)"

    if [[ "$PID" =~ ^[0-9]+$ ]]; then
        stop_tree "$PID"
    fi

    rm -f "$PIDFILE"
done

###############################################################################
# 2. Catch any surviving vLLM API-server roots.
###############################################################################

echo
echo "----------------------------------------------------------------"
echo " 2. REMAINING vLLM SERVERS"
echo "----------------------------------------------------------------"

mapfile -t ROOTS < <(
    pgrep -f "$VENV/bin/vllm serve" 2>/dev/null \
    | sort -u
)

for PID in "${ROOTS[@]}"; do
    [[ "$PID" == "$$" ]] && continue
    [[ "$PID" == "$PPID" ]] && continue

    stop_tree "$PID"
done

###############################################################################
# 3. Clean remaining ROCm compute clients from /dev/kfd.
#
# This intentionally removes ALL remaining users of the AMD compute device.
# Use this script only when you want the GPUs completely clean.
###############################################################################

echo
echo "----------------------------------------------------------------"
echo " 3. GPU COMPUTE CLIENTS"
echo "----------------------------------------------------------------"

if command -v fuser >/dev/null 2>&1 && [[ -e /dev/kfd ]]; then
    mapfile -t GPU_PIDS < <(
        fuser /dev/kfd 2>/dev/null \
        | tr ' ' '\n' \
        | grep -E '^[0-9]+$' \
        | sort -nu
    )

    if [[ "${#GPU_PIDS[@]}" -eq 0 ]]; then
        echo "No remaining /dev/kfd clients."
    else
        echo "Remaining GPU PIDs:"
        printf '  %s\n' "${GPU_PIDS[@]}"

        for PID in "${GPU_PIDS[@]}"; do
            [[ "$PID" == "$$" ]] && continue
            [[ "$PID" == "$PPID" ]] && continue

            ps -p "$PID" -o pid,ppid,stat,etime,args= 2>/dev/null || true
            kill -TERM "$PID" 2>/dev/null || true
        done

        sleep 2

        for PID in "${GPU_PIDS[@]}"; do
            [[ "$PID" == "$$" ]] && continue
            [[ "$PID" == "$PPID" ]] && continue

            if kill -0 "$PID" 2>/dev/null; then
                echo "SIGKILL GPU PID $PID"
                kill -KILL "$PID" 2>/dev/null || true
            fi
        done
    fi
else
    echo "/dev/kfd or fuser unavailable; skipping device-client sweep."
fi

###############################################################################
# 4. Remove stale PID files.
###############################################################################

rm -f \
    "$TREE"/qwen38-27B-v620.pid \
    "$TREE"/qwen38-27B-W6800X-Duo.pid \
    "$TREE"/qwen38-27B-v620-2.pid \
    "$TREE"/qwen38-27B-vllm.pid

sleep 1

###############################################################################
# 5. Final verification.
###############################################################################

echo
echo "----------------------------------------------------------------"
echo " 5. FINAL VERIFICATION"
echo "----------------------------------------------------------------"

LEFT_VLLM="$(
    pgrep -af "$VENV/bin/vllm serve" 2>/dev/null \
    || true
)"

if [[ -n "$LEFT_VLLM" ]]; then
    echo
    echo "WARNING: vLLM server process remains:"
    echo "$LEFT_VLLM"
else
    echo "VLLM_PROCESS_CLEAN_PASS"
fi

if command -v fuser >/dev/null 2>&1 && [[ -e /dev/kfd ]]; then
    LEFT_GPU="$(
        fuser /dev/kfd 2>/dev/null \
        | tr ' ' '\n' \
        | grep -E '^[0-9]+$' \
        | sort -nu \
        || true
    )"

    if [[ -n "$LEFT_GPU" ]]; then
        echo
        echo "WARNING: GPU compute processes remain:"
        for PID in $LEFT_GPU; do
            ps -p "$PID" -o pid,ppid,stat,etime,args= 2>/dev/null || true
        done
    else
        echo "GPU_PROCESS_CLEAN_PASS"
    fi
fi

echo
echo "================================================================"
echo " CLEANUP COMPLETE"
echo "================================================================"
