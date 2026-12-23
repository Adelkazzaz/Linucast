#!/bin/sh
# Build a .deb from an already-built engine binary.
#
#   packaging/debian/build-deb.sh --engine target/release/linucast-engine \
#                            --gui target/release/linucast-gui \
#                            --version 0.2.2 --arch amd64 --out dist/out
#
# Needs dpkg-deb (Debian/Ubuntu). Produces linucast_<version>_<arch>.deb.
set -eu

ENGINE=""
GUI=""
ORT=""
ORT_GIVEN=0
VERSION="0.2.3"
ARCH="amd64"
OUT="dist/out"

while [ $# -gt 0 ]; do
    case "$1" in
        --engine) ENGINE="$2"; shift 2 ;;
        --gui) GUI="$2"; shift 2 ;;
        --ort) ORT="$2"; ORT_GIVEN=1; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

# The package is only a working package if it carries the inference runtime:
# without it the person mask has nothing to run on and the window falls back to
# the ellipse. An empty --ort was silently accepted once and produced a 4 MB
# package that installed cleanly and could not segment anything.
if [ "$ORT_GIVEN" -eq 0 ]; then
    echo "--ort is required: the package must carry the ONNX Runtime it runs on" >&2
    exit 2
fi
if [ -z "$ORT" ] || [ ! -d "$ORT" ]; then
    echo "--ort was given as \"$ORT\", which is not a directory" >&2
    exit 2
fi
[ -n "$ENGINE" ] || { echo "--engine is required" >&2; exit 2; }
[ -x "$ENGINE" ] || { echo "not executable: $ENGINE" >&2; exit 2; }
command -v dpkg-deb >/dev/null || { echo "dpkg-deb not found" >&2; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

install -Dm0755 "$ENGINE" "$STAGE/usr/bin/linucast-engine"
if [ -n "${GUI:-}" ] && [ -f "$GUI" ]; then
    install -Dm0755 "$GUI" "$STAGE/usr/bin/linucast-gui"
fi
install -Dm0755 "$HERE/linucast" "$STAGE/usr/bin/linucast"
# ONNX Runtime, the one C++ library the package carries: the segmentation model
# runs on it. It goes in its own directory and the loader is told about it, so
# nothing else on the system has to agree about versions.
if [ -n "$ORT" ]; then
    # One real file and the two names the loader asks for, not three copies of
    # 34 MB. Stripped: the ONNX Runtime release carries its symbols, and a
    # package that ships them is several times the size it needs to be for no
    # benefit to anyone running it.
    real=$(readlink -f "$ORT/libonnxruntime.so" 2>/dev/null || echo "$ORT/libonnxruntime.so")
    if [ ! -f "$real" ]; then
        echo "no libonnxruntime.so in $ORT, so the package would have no inference runtime" >&2
        exit 4
    fi
    # A file with the right name and the wrong contents is the failure this
    # whole path exists to prevent: the package installs, the loader cannot use
    # it, and every check that only looked for the name passes. Refuse anything
    # that is not the size of a real ONNX Runtime build.
    size=$(stat -c %s "$real" 2>/dev/null || echo 0)
    if [ "$size" -lt 5000000 ]; then
        echo "$real is $size bytes, which is not an ONNX Runtime build" >&2
        exit 6
    fi
    # The name the loader asks for is the library's SONAME, libonnxruntime.so.1,
    # so that is the name the real file gets. Taking it from the basename of
    # whatever path the caller passed is how a package came out with no library
    # in it at all: the fetch script leaves a regular file called
    # libonnxruntime.so, and symlinking that name to itself replaced the 34 MB
    # file with a dangling link.
    install -Dm0755 "$real" "$STAGE/usr/lib/linucast/libonnxruntime.so.1"
    strip --strip-unneeded "$STAGE/usr/lib/linucast/libonnxruntime.so.1" 2>/dev/null || true
    ln -sf libonnxruntime.so.1 "$STAGE/usr/lib/linucast/libonnxruntime.so"
    if [ -f "$ORT/libonnxruntime_providers_shared.so" ]; then
        install -Dm0755 "$ORT/libonnxruntime_providers_shared.so" \
            "$STAGE/usr/lib/linucast/libonnxruntime_providers_shared.so"
    fi
    mkdir -p "$STAGE/etc/ld.so.conf.d"
    printf '# Linucast: the ONNX Runtime build the package carries\n/usr/lib/linucast\n' \
        > "$STAGE/etc/ld.so.conf.d/linucast.conf"
    if [ -f "$ORT/ThirdPartyNotices.txt" ]; then
        install -Dm0644 "$ORT/ThirdPartyNotices.txt" \
            "$STAGE/usr/share/doc/linucast/onnxruntime-ThirdPartyNotices.txt"
    fi
    if [ -f "$ORT/LICENSE" ]; then
        install -Dm0644 "$ORT/LICENSE" "$STAGE/usr/share/doc/linucast/onnxruntime-LICENSE"
    fi
fi
install -Dm0644 "$ROOT/crates/linucast-infer/models/LICENSE-mediapipe.txt" \
    "$STAGE/usr/share/doc/linucast/segmentation-model-LICENSE"
install -Dm0644 "$ROOT/crates/linucast-infer/models/PROVENANCE.md" \
    "$STAGE/usr/share/doc/linucast/segmentation-model-PROVENANCE.md"
install -Dm0644 "$HERE/linucast-engine.1" "$STAGE/usr/share/man/man1/linucast-engine.1"
install -Dm0644 "$HERE/linucast-engine.1" "$STAGE/usr/share/man/man1/linucast.1"
gzip -9n "$STAGE/usr/share/man/man1/linucast-engine.1" "$STAGE/usr/share/man/man1/linucast.1"
install -Dm0644 "$HERE/linucast.desktop" "$STAGE/usr/share/applications/linucast.desktop"
install -Dm0644 "$HERE/60-linucast.rules" "$STAGE/usr/lib/udev/rules.d/60-linucast.rules"
if [ -f "$ROOT/assets/linucast-logo.png" ]; then
    install -Dm0644 "$ROOT/assets/linucast-logo.png" \
        "$STAGE/usr/share/icons/hicolor/256x256/apps/linucast.png"
fi
install -Dm0644 "$ROOT/README.md" "$STAGE/usr/share/doc/linucast/README.md"
if [ -f "$ROOT/LICENSE" ]; then
    install -Dm0644 "$ROOT/LICENSE" "$STAGE/usr/share/doc/linucast/copyright"
fi
cat > "$STAGE/usr/share/doc/linucast/changelog" <<CHANGELOG
linucast ($VERSION) stable; urgency=medium

  * Rust engine: V4L2 capture, compositor, v4l2loopback output.
  * New: running linucast with no arguments opens a window - live preview,
    camera and effect pickers, start and stop. Closing the window leaves the
    virtual camera running; running linucast again reopens it, and
    linucast --stop ends it.
  * New: circle mode, a feathered circular crop, in the window and on the
    command line as --mask circle --mask-size. The full frame is still the
    default.
  * New: levelled logging (-v, -vv, --log-file) and --diagnose, which prints one
    report with the kernel, module and package versions, the devices present
    and a self test.
  * Blur strength now scales with the frame, so one strength means the same
    amount at any resolution.
  * The virtual camera path passes in CI on a v4l2loopback device; a physical
    camera on a normal desktop has not been confirmed yet. See issue #3.

 -- Adel Kazzaz <contact.kazzaz@gmail.com>  $(date -R)
CHANGELOG
gzip -9n "$STAGE/usr/share/doc/linucast/changelog"

chmod 755 "$STAGE"
mkdir -p "$STAGE/DEBIAN"
SIZE=$(du -sk "$STAGE" | cut -f1)
sed -e "s/@VERSION@/$VERSION/" -e "s/@ARCH@/$ARCH/" -e "s/@SIZE@/$SIZE/" \
    "$HERE/control.in" > "$STAGE/DEBIAN/control"
install -Dm0755 "$HERE/postinst" "$STAGE/DEBIAN/postinst"
install -Dm0755 "$HERE/prerm" "$STAGE/DEBIAN/prerm"

mkdir -p "$OUT"
DEB="$OUT/linucast_${VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group --build "$STAGE" "$DEB" >/dev/null
if [ -n "$ORT" ]; then
    # Check the bytes in the built package, not the names in it: unpack it and
    # stat the file the loader will open.
    check=$(mktemp -d)
    dpkg-deb -x "$DEB" "$check" || exit 5
    lib="$check/usr/lib/linucast/libonnxruntime.so.1"
    if [ ! -f "$lib" ]; then
        echo "the package has no ONNX Runtime in it at $lib" >&2
        rm -rf "$check"
        exit 5
    fi
    got=$(stat -c %s "$lib")
    rm -rf "$check"
    if [ "$got" -lt 5000000 ]; then
        echo "the ONNX Runtime in the package is $got bytes, not a real build" >&2
        exit 7
    fi
    echo "the package carries $got bytes of ONNX Runtime"
fi
echo "built $DEB"
dpkg-deb --info "$DEB" | sed -n '1,12p'
