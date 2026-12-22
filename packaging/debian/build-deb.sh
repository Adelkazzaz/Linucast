#!/bin/sh
# Build a .deb from an already-built engine binary.
#
#   packaging/debian/build-deb.sh --engine rust/target/release/linucast-engine \
#                            --version 0.2.0 --arch amd64 --out dist/out
#
# Needs dpkg-deb (Debian/Ubuntu). Produces linucast_<version>_<arch>.deb.
set -eu

ENGINE=""
VERSION="0.2.0"
ARCH="amd64"
OUT="dist/out"

while [ $# -gt 0 ]; do
    case "$1" in
        --engine) ENGINE="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -n "$ENGINE" ] || { echo "--engine is required" >&2; exit 2; }
[ -x "$ENGINE" ] || { echo "not executable: $ENGINE" >&2; exit 2; }
command -v dpkg-deb >/dev/null || { echo "dpkg-deb not found" >&2; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

install -Dm0755 "$ENGINE" "$STAGE/usr/bin/linucast-engine"
install -Dm0644 "$HERE/linucast-engine.1" "$STAGE/usr/share/man/man1/linucast-engine.1"
gzip -9n "$STAGE/usr/share/man/man1/linucast-engine.1"
install -Dm0644 "$HERE/linucast.desktop" "$STAGE/usr/share/applications/linucast.desktop"
install -Dm0644 "$HERE/60-linucast.rules" "$STAGE/usr/lib/udev/rules.d/60-linucast.rules"
if [ -f "$ROOT/python_core/assets/linucast-logo.png" ]; then
    install -Dm0644 "$ROOT/python_core/assets/linucast-logo.png" \
        "$STAGE/usr/share/icons/hicolor/256x256/apps/linucast.png"
fi
install -Dm0644 "$ROOT/README.md" "$STAGE/usr/share/doc/linucast/README.md"
if [ -f "$ROOT/LICENSE" ]; then
    install -Dm0644 "$ROOT/LICENSE" "$STAGE/usr/share/doc/linucast/copyright"
fi
cat > "$STAGE/usr/share/doc/linucast/changelog" <<CHANGELOG
linucast ($VERSION) stable; urgency=medium

  * Rust engine: V4L2 capture, compositor, v4l2loopback output.
  * Virtual camera path is not verified on hardware yet; see the README.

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
echo "built $DEB"
dpkg-deb --info "$DEB" | sed -n '1,12p'
