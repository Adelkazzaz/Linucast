#!/bin/sh
# The virtual camera's frame rate, measured with a real consumer.
#
# ffmpeg opens the loopback device and reads it for SECONDS_TO_READ seconds in
# three configurations: the engine on its own, the window open, and the window
# closed (the process still running, exactly as closing it leaves it). The
# number that has to hold is the first column: what a program on the other end
# of the virtual camera actually receives.
#
# Needs: v4l2loopback loaded on $OUT, ffmpeg, xvfb-run.
set -eu

OUT=${OUT:-/dev/video10}
SECONDS_TO_READ=${SECONDS_TO_READ:-10}
WARMUP=${WARMUP:-4}
RES=${RES:-1280x720}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENGINE="$ROOT/target/release/linucast-engine"
GUI="$ROOT/target/release/linucast-gui"

bad=0

# Each configuration starts from a device nobody is holding. A writer that was
# killed a moment ago can leave the loopback node in a state the next one cannot
# open, which is how the window-open configuration failed while the engine
# before it passed. Recreating the device between configurations removes that
# variable instead of leaving it in the measurement.
reset_device() {
    if [ -e "$OUT" ] && v4l2-ctl -d "$OUT" --info >/dev/null 2>&1; then
        return 0
    fi
    if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
        echo "-- recreating $OUT"
        sudo modprobe -r v4l2loopback 2>/dev/null || true
        sudo modprobe v4l2loopback "video_nr=${OUT#/dev/video}" card_label=LinucastTest exclusive_caps=1 2>/dev/null || true
        for _ in $(seq 1 20); do [ -e "$OUT" ] && break; sleep 0.2; done
        sudo chmod 666 "$OUT" 2>/dev/null || true
    fi
}

measure() {
    label=$1
    shift
    if [ ! -e "$OUT" ]; then
        echo "::error::$label: $OUT is not there before this configuration started"
        bad=1
        return 0
    fi
    app_log="/tmp/frame-rate-$label.log"
    ff_log="/tmp/frame-rate-$label.ffmpeg.log"
    "$@" >"$app_log" 2>&1 &
    pid=$!
    sleep "$WARMUP"
    ffmpeg -hide_banner -loglevel info -f v4l2 -i "$OUT" -t "$SECONDS_TO_READ" -f null - \
        >/dev/null 2>"$ff_log" || true
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    sleep 1
    frames=$(grep -oE 'frame=[ ]*[0-9]+' "$ff_log" | tail -1 | grep -oE '[0-9]+' || true)
    [ -n "${frames:-}" ] || frames=0
    fps=$(awk -v f="$frames" -v s="$SECONDS_TO_READ" 'BEGIN{printf "%.1f", f/s}')
    app_fps=$(grep -oE '[0-9.]+ fps' "$app_log" | tail -1 | grep -oE '^[0-9.]+' || true)
    [ -n "${app_fps:-}" ] || app_fps="not printed"
    # The window prints where its milliseconds went; carry that into the run.
    grep -E "ms per frame" "$app_log" | tail -1 | while IFS= read -r line; do
        echo "::warning::$label stages: $line"
    done
    printf '| %s | %s | %s | %s |\n' "$label" "$frames" "$fps" "$app_fps"
    # Also as an annotation: a check-run annotation is readable without a token,
    # the job log is not, and these four numbers are the whole point of the job.
    echo "::warning::frame rate, $label: ffmpeg read $frames frames in ${SECONDS_TO_READ}s ($fps fps), the app says $app_fps fps"
    if [ "$frames" -eq 0 ]; then
        # A measurement that measured nothing is not a pass. Say why, in the
        # only place that is readable without a token.
        bad=1
        echo "::error::$label: ffmpeg read no frames. ffmpeg said:"
        tail -6 "$ff_log" | while IFS= read -r line; do
            [ -z "$line" ] && continue
            echo "::error::  $line"
        done
        echo "::error::$label: the app said:"
        tail -8 "$app_log" | while IFS= read -r line; do
            [ -z "$line" ] && continue
            echo "::error::  $line"
        done
    fi
}

reset_device

echo "| configuration | frames ffmpeg read in ${SECONDS_TO_READ}s | frames per second | the app's own line |"
echo "| --- | --- | --- | --- |"
measure "engine, no window" "$ENGINE" -v --source test --sink v4l2 --output "$OUT" \
    --resolution "$RES" --fps 30 --mask ellipse --mode blur
reset_device
measure "window open" xvfb-run -a -s "-screen 0 1400x900x24" "$GUI" --on \
    --input "Test pattern (no camera)" --output "$OUT" --resolution "$RES"
reset_device
measure "window closed" xvfb-run -a -s "-screen 0 1400x900x24" "$GUI" --on --hidden \
    --input "Test pattern (no camera)" --output "$OUT" --resolution "$RES"

echo
echo "device: $(ls -l "$OUT" 2>&1)"
v4l2-ctl --list-devices 2>&1 | head -6 || true
echo "logs: /tmp/frame-rate-*.log and /tmp/frame-rate-*.ffmpeg.log"
if [ "$bad" -ne 0 ]; then
    echo "at least one configuration read no frames: this is not a measurement" >&2
    exit 1
fi
