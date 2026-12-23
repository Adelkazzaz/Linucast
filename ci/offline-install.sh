#!/bin/sh
# Prove the package installs and runs on a machine with no network.
#
# Two containers on one clean base:
#   1. with the network, install everything the package depends on, and nothing
#      else, then snapshot it;
#   2. from that snapshot with the network cut, install the .deb from the file,
#      run both binaries and use them.
#
# Step 2 is the claim. If it cannot pass, that is the answer: the install needs
# the network, and this script says so instead of hiding it.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEB=${DEB:-$(ls "$ROOT"/dist/out/linucast_*.deb | head -1)}
BASE=${BASE:-ubuntu:24.04}
IMAGE=linucast-offline:local
WORK=$(mktemp -d)
cp "$DEB" "$WORK/"
trap 'rm -rf "$WORK"' EXIT
name=$(basename "$DEB")
echo "package: $name ($(stat -c %s "$DEB") bytes)"

deps=$(dpkg-deb -f "$DEB" Depends | sed 's/([^)]*)//g' | tr ',' ' ')
echo "declared dependencies: $deps"

echo
echo "== step 1: a clean base with the network, dependencies only"
cat > "$WORK/Dockerfile" <<EOF
FROM $BASE
RUN apt-get update -qq \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends $deps xvfb strace ffmpeg \
 && apt-get clean && rm -rf /var/lib/apt/lists/*
EOF
docker build -q -t "$IMAGE" "$WORK" >/dev/null
echo "the dependency-only image is built: $IMAGE"

echo
echo "== step 2: the same base, network cut, install from the file and use it"
set +e
docker run --rm --network none -v "$WORK:/pkg:ro" "$IMAGE" sh -c '
    set -eux
    # The package itself, before anything touches it: if the runtime is not in
    # here, nothing later can put it on the disk. First, so that it survives in
    # the first lines of a log nobody can read without a token.
    echo "--- the package handed to this container"
    ls -l /pkg/ | tail -2
    echo "DEB: $(stat -c %s /pkg/*.deb) bytes"
    echo "DEB-ENTRIES: $(dpkg-deb -c /pkg/*.deb | grep -c .) files"
    dpkg-deb -c /pkg/*.deb | grep -i onnx || echo "the .deb has no onnxruntime file in it at all"
    echo "--- installing"
    apt-get update -qq 2>/dev/null || echo "no network: apt update skipped, as expected"
    # dpkg first: it unpacks the files even when a dependency cannot be
    # configured, and this run is about the files, not about apt being happy
    # with no network.
    DEBIAN_FRONTEND=noninteractive dpkg -i /pkg/*.deb \
        || DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends /pkg/*.deb \
        || echo "the install reported a problem; looking at what landed anyway"
    echo "--- installed"
    dpkg -s linucast | sed -n "1,6p"
    echo "--- what the package put on disk"
    dpkg -L linucast | grep -i onnx || echo "no onnxruntime file was installed"
    ls -l /usr/lib/linucast/ || echo "there is no /usr/lib/linucast"
    echo "PAYLOAD: $(stat -Lc %s /usr/lib/linucast/libonnxruntime.so.1 2>/dev/null || echo missing) bytes of ONNX Runtime"
    echo "ONNX-CACHE: $(ldconfig -p | grep -c onnxruntime || true) entries"
    ldconfig -p | grep -i onnxruntime || echo "ONNX-CACHE: nothing"
    echo "LDD: $(ldd /usr/bin/linucast-engine 2>&1 | tr -s " " | tr "\n" ";")"
    # The engine links against ONNX Runtime at load time. If the loader cannot
    # find it, nothing below is a measurement of the model, so stop here and say
    # so instead of letting a fallback make the job green.
    if ldd /usr/bin/linucast-engine 2>&1 | grep -q "libonnxruntime.*not found"; then
        echo "the installed engine cannot find its inference runtime" >&2
        exit 9
    fi
    echo "--- engine, with the segmentation model, no network"
    linucast-engine --version
    linucast-engine --source test --sink png --png-dir /tmp/frames --frames 20 \
        --mask model --mode blur -v 2>&1 | tee /tmp/model-run.log | tail -5
    ls /tmp/frames | head -3
    # "mask source:" with the model name, and no fallback warning: that is what
    # separates "the model ran from the package" from "the ellipse did".
    grep -i "mask source:" /tmp/model-run.log || { echo "the engine never said which mask it used" >&2; exit 10; }
    if grep -qi "using the ellipse instead" /tmp/model-run.log; then
        echo "the model did not answer and the ellipse was used: the package is not proven" >&2
        exit 11
    fi
    echo "MASK: $(grep -i "mask source:" /tmp/model-run.log | tail -1)"
    echo "--- the engine under strace: any socket at all?"
    strace -f -e trace=network -o /tmp/net.txt linucast-engine --source test \
        --sink file --sink-file /tmp/out.rgb --frames 30 --mask model || true
    echo "network syscalls: $(grep -c . /tmp/net.txt || echo 0)"
    echo "NET-FAMILIES: $(grep -oE "AF_[A-Z0-9]+" /tmp/net.txt | sort | uniq -c | tr "\n" " ")"
    grep -E "socket|connect" /tmp/net.txt | head -5 || echo "none"
    # A count on its own says nothing: AF_UNIX and AF_NETLINK are local. What
    # must not appear is an internet socket.
    if grep -qE "AF_INET|AF_INET6" /tmp/net.txt; then
        echo "the engine opened an internet socket: this is not offline" >&2
        grep -E "AF_INET|AF_INET6" /tmp/net.txt | head -5 >&2
        exit 12
    fi
    echo "::warning::offline: network syscalls during an engine run with the model: $(grep -c . /tmp/net.txt || echo 0)"
    echo "--- the window, headless, no network"
    xvfb-run -a -s "-screen 0 1280x800x24" timeout 20 linucast-gui --on --hidden \
        --input "Test pattern (no camera)" --output /dev/video10 2>&1 | head -8 || true
    echo "--- done"
' > /tmp/offline-step2.log 2>&1
# Not piped into tee: the pipeline status would be tee's, and a container that
# failed its own checks would read as a pass.
status=$?
cat /tmp/offline-step2.log
set -e
if [ "$status" -ne 0 ]; then
    echo
    echo "== the offline run failed with $status; the container's last words:"
    tail -25 /tmp/offline-step2.log
    # Annotations are readable without a token; the job log is not.
    # Both ends: the head says which package the container was given and what
    # the install put on disk, the tail says what failed.
    { head -30 /tmp/offline-step2.log; echo "---"; tail -20 /tmp/offline-step2.log; } | while IFS= read -r line; do
        [ -z "$line" ] && continue
        echo "::error::offline: $line"
    done
    exit "$status"
fi
echo
echo "== offline install and run: passed"
echo "::warning::offline install and run passed with the network cut"
# The numbers the README and the release notes need, read from the run itself
# rather than estimated.
size=$(stat -c %s "$DEB")
echo "::warning::package: $name is $size bytes ($((size / 1024)) KB)"
grep -E "^network syscalls:" /tmp/offline-step2.log | tail -1 | while IFS= read -r line; do
    echo "::warning::offline: $line"
done
grep -E "^(ONNX-CACHE|LDD|PAYLOAD|MASK|NET-FAMILIES):" /tmp/offline-step2.log | head -5 | while IFS= read -r line; do
    echo "::warning::$(printf '%s' "$line" | cut -c1-300)"
done
