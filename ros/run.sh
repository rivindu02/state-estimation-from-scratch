#!/usr/bin/env bash
# Start the replay node and RViz. Arguments go to replay.py, for example:
#   ros/run.sh --scenario symmetric --speed 2
# On the host this enters the distrobox first (DISTROBOX=name, default devbox).
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! compgen -G "/opt/ros/*/setup.bash" >/dev/null; then
    if [[ -n "${IN_DISTROBOX_RUN:-}" ]]; then
        echo "No ROS 2 in /opt/ros inside the container" >&2
        exit 1
    fi
    exec distrobox enter "${DISTROBOX:-devbox}" -- env IN_DISTROBOX_RUN=1 bash "$here/run.sh" "$@"
fi

source /opt/ros/*/setup.bash
log="${TMPDIR:-/tmp}/state-estimation-rviz.log"
# RViz's renderer (Ogre, GLX) needs X11. Under Wayland it aborts, so use XWayland.
QT_QPA_PLATFORM=xcb rviz2 -d "$here/view.rviz" >"$log" 2>&1 &
rviz=$!
# RViz quits on SIGINT; anything still running a second later is killed.
trap 'kill -INT $(jobs -p) 2>/dev/null; sleep 1; kill -KILL $(jobs -p) 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
sleep 2  # let RViz subscribe before the run starts
if ! kill -0 "$rviz" 2>/dev/null; then
    echo "RViz failed to start. Last lines of $log:" >&2
    tail -5 "$log" >&2
    exit 1
fi
python3 "$here/replay.py" "$@" &
wait -n || true  # closing RViz or stopping the replay ends both
