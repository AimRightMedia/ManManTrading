#!/usr/bin/env bash
# Railway entry point: runs the scheduled loop, the 5-minute watchdog and the
# password-protected dashboard in one container. See deploy/railway/README.md.
#
# Everything the robot remembers (state/, logs/, cache/, reports/ and the .env
# holding the TradeStation refresh token) lives on the Railway volume, so a
# redeploy or restart picks up exactly where it left off.
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$APP_DIR"

fail() { echo "STARTUP ERROR: $*" >&2; exit 1; }

# --- 1. The volume -----------------------------------------------------------
DATA_DIR="${RAILWAY_VOLUME_MOUNT_PATH:-${ADESK_DATA_DIR:-}}"
[ -n "$DATA_DIR" ] || fail "no volume attached. In Railway: right-click the service > Attach volume, mount path /data."
mkdir -p "$DATA_DIR"
for d in state logs cache reports; do
    mkdir -p "$DATA_DIR/$d"
    if [ ! -L "$APP_DIR/$d" ]; then
        rm -rf "${APP_DIR:?}/$d"
        ln -s "$DATA_DIR/$d" "$APP_DIR/$d"
    fi
done

# --- 2. The dashboard password (the page is on the public internet) -----------
PW="${ADESK_DASHBOARD_PASSWORD:-}"
[ "${#PW}" -ge 12 ] \
    || fail "set the ADESK_DASHBOARD_PASSWORD variable (at least 12 characters). The dashboard will not start without it."

# --- 3. The TradeStation refresh token ------------------------------------------
# TradeStation may hand out a new refresh token when the old one is used. The robot
# saves the new one to $ENV_FILE, so after the first boot that file is the source of
# truth. The Railway variable is copied in only when it is new (you logged in again).
ENV_FILE="$DATA_DIR/.env"
SEED_FILE="$DATA_DIR/.refresh_token_seed"
umask 077
if [ -n "${TS_REFRESH_TOKEN:-}" ]; then
    seed="$(printf '%s' "$TS_REFRESH_TOKEN" | sha256sum | cut -d' ' -f1)"
    if [ ! -f "$ENV_FILE" ] || [ "$(cat "$SEED_FILE" 2>/dev/null)" != "$seed" ]; then
        printf 'TS_REFRESH_TOKEN=%s\n' "$TS_REFRESH_TOKEN" > "$ENV_FILE"
        printf '%s\n' "$seed" > "$SEED_FILE"
        echo "refresh token copied from the TS_REFRESH_TOKEN variable onto the volume"
    fi
fi
[ -f "$ENV_FILE" ] || fail "set the TS_REFRESH_TOKEN variable (run 'python main.py login' on your own computer and copy it from .env)."
unset TS_REFRESH_TOKEN   # the volume copy (possibly rotated since) wins

RUN=(python "$APP_DIR/main.py" --env-file "$ENV_FILE")
"${RUN[@]}" validate || fail "configuration is incomplete (the lines above name what is missing)."

# --- 4. Start the three processes ----------------------------------------------
"${RUN[@]}" loop &
LOOP=$!

(
    while true; do
        if [ "$(TZ=America/New_York date +%u)" -le 5 ]; then
            "${RUN[@]}" monitor-tick >> logs/monitor-tick.log 2>&1 \
                || echo "monitor-tick failed; see logs/monitor-tick.log" >&2
        fi
        sleep 300
    done
) &
WATCH=$!

python -m streamlit run "$APP_DIR/adesk/monitor/app.py" \
    --server.headless true \
    --server.address 0.0.0.0 \
    --server.port "${PORT:-8501}" \
    --browser.gatherUsageStats false \
    --client.toolbarMode minimal \
    -- --env-file "$ENV_FILE" &
DASH=$!

stop_all() {
    kill -TERM "$LOOP" 2>/dev/null || true   # the loop finishes its cycle, saves state, exits
    kill -TERM "$WATCH" "$DASH" 2>/dev/null || true
    wait || true
}
trap 'echo "shutting down (redeploy or stop)"; stop_all; exit 0' TERM INT

# If any one of them dies, stop the rest so Railway restarts the whole service.
wait -n || true
echo "a process exited unexpectedly; restarting the service" >&2
stop_all
exit 1
