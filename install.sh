#!/usr/bin/env bash
# Linucast installer.
#
#   curl -fsSL https://adelkazzaz.github.io/Linucast/install.sh | sudo bash
#
# Adds the signed Linucast APT repository and installs the package. Safe to run
# twice: the keyring and the source list are written, not appended.
set -euo pipefail

REPO_URL="https://adelkazzaz.github.io/Linucast/apt"
KEYRING="/usr/share/keyrings/linucast.gpg"
SOURCES="/etc/apt/sources.list.d/linucast.list"

die() {
    printf 'linucast: %s\n' "$*" >&2
    exit 1
}

say() {
    printf 'linucast: %s\n' "$*"
}

# --- who are we ------------------------------------------------------------
[ "$(id -u)" -eq 0 ] || die "this needs root: curl -fsSL https://adelkazzaz.github.io/Linucast/install.sh | sudo bash"

# --- what is this machine --------------------------------------------------
[ -r /etc/os-release ] || die "cannot read /etc/os-release, so this system is unsupported"
# shellcheck disable=SC1091
. /etc/os-release
case " ${ID:-} ${ID_LIKE:-} " in
    *debian* | *ubuntu*) ;;
    *)
        die "unsupported distribution: ${PRETTY_NAME:-unknown}. Linucast packages are built for Debian and Ubuntu only."
        ;;
esac
command -v apt-get >/dev/null 2>&1 || die "apt-get is missing, so this is not a Debian-style system"
command -v gpg >/dev/null 2>&1 || {
    say "installing gnupg and curl first"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y --no-install-recommends gnupg curl ca-certificates >/dev/null
}

export DEBIAN_FRONTEND=noninteractive

# --- the archive key -------------------------------------------------------
say "fetching the archive key"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
curl -fsSL "$REPO_URL/linucast-archive-keyring.asc" -o "$tmp" ||
    die "could not download the archive key from $REPO_URL"

install -d -m 0755 "$(dirname "$KEYRING")"
gpg --dearmor --yes -o "$KEYRING" <"$tmp" || die "could not install the archive key"

# --- the source line -------------------------------------------------------
# Written, never appended, so running this twice leaves exactly one entry.
printf 'deb [signed-by=%s] %s stable main\n' "$KEYRING" "$REPO_URL" >"$SOURCES"
say "repository configured in $SOURCES"

# --- install ---------------------------------------------------------------
say "updating package lists"
apt-get update -qq || die "apt-get update failed; the repository did not answer"

say "installing linucast"
apt-get install -y linucast || die "apt-get install linucast failed"

version="$(dpkg-query -W -f='${Version}' linucast 2>/dev/null || echo unknown)"
cat <<EOF

linucast $version is installed.

Start the virtual camera with:

    linucast-engine --virtual-cam

Then pick "Linucast" as the camera in Zoom, Meet, Teams or OBS.
The virtual camera needs the v4l2loopback kernel module; if it is missing,
install v4l2loopback-dkms.
EOF
