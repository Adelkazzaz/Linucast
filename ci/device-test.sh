#!/usr/bin/env bash
# End-to-end proof of the loopback path.
#
# Loads v4l2loopback, runs the engine into it, then reads the device back with
# ffmpeg (an independent consumer, not our own capture code) and asserts that
# real frames come out with the compositor's work visible in them.
#
# Needs root for modprobe. Run as: sudo -v && ./ci/device-test.sh
# Env: LINUCAST_TEST_OUTPUT (default /dev/video10), FRAMES (default 120),
#      ENGINE (default target/release/linucast-engine)
set -uo pipefail

DEV="${LINUCAST_TEST_OUTPUT:-/dev/video10}"
NR="${DEV##*/video}"
FRAMES="${FRAMES:-120}"
ENGINE="${ENGINE:-$(cd "$(dirname "$0")/.." && pwd)/target/release/linucast-engine}"
RES="${RES:-640x480}"
W="${RES%x*}"; H="${RES#*x}"
fail() {
    echo "FAIL: $*" >&2
    # One compact block, written while the engine may still hold the device, so
    # the CI annotation step can quote it within its ten-line budget.
    {
        echo "FAIL: $*"
        echo "kernel: $(uname -r)"
        lsmod | grep -E '^v4l2loopback' || echo "v4l2loopback not loaded"
        ls -l "$DEV" 2>&1 | head -1
        v4l2-ctl -d "$DEV" --info 2>&1 | tr -s ' \n' ' ' | cut -c1-200
        echo
        echo "engine log: $(grep -E 'first frame written|output:|capture open|writing|ERROR|WARN' /tmp/linucast-engine.log 2>/dev/null | head -4 | tr '\n' ' ')"
    } > /tmp/diag.txt 2>&1
    echo "--- context ---"
    uname -r
    lsmod | grep -E 'v4l2loopback|vivid' || echo "v4l2loopback not loaded"
    ls -l /dev/video* 2>&1 | head -5
    dmesg 2>/dev/null | tail -15 || true
    exit 1
}

echo "== device test =="
echo "engine: $ENGINE"
echo "device: $DEV (video_nr=$NR)"
[ -x "$ENGINE" ] || fail "engine binary not found at $ENGINE (cargo build --release)"
sudo -n true 2>/dev/null || fail "needs passwordless sudo for modprobe"

echo "-- loading v4l2loopback"
if ! lsmod | grep -q '^v4l2loopback'; then
  sudo modprobe v4l2loopback "video_nr=$NR" "card_label=LinucastTest" exclusive_caps=1 \
    || fail "modprobe v4l2loopback failed (is v4l2loopback-dkms installed for $(uname -r)?)"
fi
for _ in $(seq 1 20); do [ -e "$DEV" ] && break; sleep 0.2; done
[ -e "$DEV" ] || fail "$DEV never appeared"

echo "-- starting the engine"
# -v so the log carries the progress lines this test asserts on: a normal run is
# deliberately quiet, and the quiet default is what made the first tag run fail.
"$ENGINE" -v --source test --sink v4l2 --output "$DEV" --resolution "$RES" \
          --mask ellipse --mode blur --feather 9 --frames $((FRAMES * 4)) \
          > /tmp/linucast-engine.log 2>&1 &
ENGINE_PID=$!
trap 'kill $ENGINE_PID 2>/dev/null; wait $ENGINE_PID 2>/dev/null' EXIT

sleep 2
grep -qE "writing|first frame written" /tmp/linucast-engine.log || { cat /tmp/linucast-engine.log; fail "engine did not open the device"; }

echo "-- reading back with ffmpeg (independent consumer)"
RAW=/tmp/linucast-readback.gray
# timeout: a writer that never delivers must fail the job, not hang it
timeout -k 10 60 ffmpeg -hide_banner -loglevel error -f v4l2 -i "$DEV" -frames:v 10 \
       -f rawvideo -pix_fmt gray "$RAW" -y || fail "ffmpeg could not read $DEV"
SIZE=$(stat -c%s "$RAW")
EXPECT=$((W * H * 10))
[ "$SIZE" -eq "$EXPECT" ] || fail "read $SIZE bytes, expected $EXPECT"

python3 - "$RAW" "$W" "$H" <<'PY' || fail "frame content check failed"
import sys
raw, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
data = open(raw, 'rb').read()
frames = len(data) // (w * h)
if frames < 5:
    print(f"only {frames} frames"); sys.exit(1)
def stats(frame):
    # centre ellipse vs the four corners
    cx0, cx1 = w // 3, 2 * w // 3
    cy0, cy1 = h // 3, 2 * h // 3
    centre = [frame[y * w + x] for y in range(cy0, cy1, 3) for x in range(cx0, cx1, 3)]
    corner = []
    for y in range(0, h // 6):
        for x in range(0, w // 6):
            corner.append(frame[y * w + x])
            corner.append(frame[y * w + (w - 1 - x)])
    def var(v):
        m = sum(v) / len(v)
        return sum((x - m) ** 2 for x in v) / len(v)
    return var(centre), var(corner)
variances = []
for i in range(min(frames, 10)):
    f = data[i * w * h:(i + 1) * w * h]
    if max(f) == 0:
        print(f"frame {i} is entirely black"); sys.exit(1)
    variances.append(stats(f))
vc = sum(v[0] for v in variances) / len(variances)
vk = sum(v[1] for v in variances) / len(variances)
print(f"frames={frames} centre_variance={vc:.1f} corner_variance={vk:.1f}")
if vc < 100:
    print("centre is not sharp: the mask or the compositor did not run")
    sys.exit(1)
if vk > vc * 0.5:
    print("corners are as sharp as the centre: blur was not applied")
    sys.exit(1)
print("PASS: frames arrived, centre sharp, corners blurred")
PY

echo "-- reading back with the engine's own capture path"
timeout -k 10 60 "$ENGINE" --source v4l2 --input "$DEV" --sink none --resolution "$RES" \
          --frames 20 --stats-every 60 2>&1 | grep -E "REPORT" \
    || fail "engine could not capture its own output"

kill $ENGINE_PID 2>/dev/null; wait $ENGINE_PID 2>/dev/null
trap - EXIT
echo "== device test PASSED =="
