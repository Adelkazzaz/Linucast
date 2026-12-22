#!/bin/sh
# Assemble (and sign) a Debian APT repository from a directory of .debs.
#
#   packaging/apt/build-repo.sh --debs dist/out --out packaging/apt \
#                          --key <gpg-key-id> [--suite stable] [--arch amd64]
#
# Produces the layout GitHub Pages serves:
#   public/apt/... is what the user's sources.list points at, so publish the
#   contents of --out under the /apt path of the Pages site.
#
# Requires dpkg-scanpackages (dpkg-dev) and gpg. Without --key the repo is
# built unsigned, which is only useful for a dry run.
set -eu

DEBS="dist/out"
OUT="dist/apt"
KEY=""
SUITE="stable"
ARCH="amd64"

while [ $# -gt 0 ]; do
    case "$1" in
        --debs) DEBS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        --suite) SUITE="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

command -v dpkg-scanpackages >/dev/null || { echo "dpkg-scanpackages not found (apt install dpkg-dev)" >&2; exit 2; }
[ -d "$DEBS" ] || { echo "no such directory: $DEBS" >&2; exit 2; }

BIN="$OUT/dists/$SUITE/main/binary-$ARCH"
POOL="$OUT/pool/main"
mkdir -p "$BIN" "$POOL"

# keep every version we have ever published: apt needs the old ones only until
# an upgrade completes, but a pool that keeps them makes pinning possible
for deb in "$DEBS"/*.deb; do
    [ -e "$deb" ] || continue
    cp -f "$deb" "$POOL/"
done

# the redirect stays outside the subshell: $BIN is built from $OUT, so it
# would be wrong once we cd into $OUT when $OUT is a relative path
( cd "$OUT" && dpkg-scanpackages --multiversion pool /dev/null ) > "$BIN/Packages"
gzip -9nc "$BIN/Packages" > "$BIN/Packages.gz"

DATE=$(date -Ru)
RELEASE="$OUT/dists/$SUITE/Release"
{
    echo "Origin: Linucast"
    echo "Label: Linucast"
    echo "Suite: $SUITE"
    echo "Codename: $SUITE"
    echo "Architectures: $ARCH"
    echo "Components: main"
    echo "Description: Linucast virtual camera packages"
    echo "Date: $DATE"
    echo "MD5Sum:"
    for f in "$BIN/Packages" "$BIN/Packages.gz"; do
        rel=${f#"$OUT/dists/$SUITE/"}
        printf " %s %16s %s\n" "$(md5sum "$f" | cut -d' ' -f1)" "$(stat -c%s "$f")" "$rel"
    done
    echo "SHA256:"
    for f in "$BIN/Packages" "$BIN/Packages.gz"; do
        rel=${f#"$OUT/dists/$SUITE/"}
        printf " %s %16s %s\n" "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -c%s "$f")" "$rel"
    done
} > "$RELEASE"

if [ -n "$KEY" ]; then
    command -v gpg >/dev/null || { echo "gpg not found" >&2; exit 2; }
    # --batch plus loopback pinentry: never wait for a prompt on CI. A key that
    # does have a passphrase reads it from APT_GPG_PASSPHRASE.
    set -- --batch --yes --pinentry-mode loopback
    if [ -n "${APT_GPG_PASSPHRASE:-}" ]; then
        set -- "$@" --passphrase "$APT_GPG_PASSPHRASE"
    fi
    gpg "$@" --local-user "$KEY" --detach-sign --armor -o "$RELEASE.gpg" "$RELEASE"
    gpg "$@" --local-user "$KEY" --clearsign -o "$OUT/dists/$SUITE/InRelease" "$RELEASE"
    gpg --armor --export "$KEY" > "$OUT/linucast-archive-keyring.asc"
    echo "signed with $KEY"
else
    echo "WARNING: built unsigned; apt will refuse this repository unless trusted=yes" >&2
fi

echo "repository at $OUT"
echo "user setup:"
echo "  curl -fsSL <pages-url>/apt/linucast-archive-keyring.asc | sudo gpg --dearmor -o /usr/share/keyrings/linucast.gpg"
echo "  echo 'deb [signed-by=/usr/share/keyrings/linucast.gpg] <pages-url>/apt $SUITE main' | sudo tee /etc/apt/sources.list.d/linucast.list"
echo "  sudo apt update && sudo apt install linucast"
