#!/bin/sh
# Fetch the ONNX Runtime build that Linucast links against.
#
#   lib=$(ci/fetch-ort.sh .ort)          # prints the directory ORT_LIB_LOCATION wants
#   ORT_LIB_LOCATION=$lib ORT_PREFER_DYNAMIC_LINK=1 cargo build --release
#
# Pinned by version and SHA-256: the same bytes every time, and a mismatch stops
# the build instead of quietly linking something else. Nothing here runs at
# install time or at run time; the package carries the library.
set -eu

VERSION=1.32.0
SHA256_LINUX_X64=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
DEST="${1:-.ort}"

case "$(uname -m)" in
    x86_64|amd64)  arch=x64;     want=$SHA256_LINUX_X64 ;;
    aarch64|arm64) arch=aarch64; want=${SHA256_LINUX_AARCH64:-} ;;
    *) echo "no ONNX Runtime build pinned for $(uname -m)" >&2; exit 2 ;;
esac

# Always answer with an absolute path: the caller must not have to guess
# whether the script was given a relative directory, and a cache hit and a
# fresh fetch must return the same shape.
abs_lib() {
    (cd "$DEST/lib" && pwd)
}

if [ -f "$DEST/lib/libonnxruntime.so" ]; then
    abs_lib
    exit 0
fi

url="https://github.com/microsoft/onnxruntime/releases/download/v$VERSION/onnxruntime-linux-$arch-$VERSION.tgz"
tmp=$(mktemp)
echo "fetching $url" >&2
curl -fsSL "$url" -o "$tmp"
if [ -n "$want" ]; then
    echo "$want  $tmp" | sha256sum -c - >/dev/null || {
        echo "the ONNX Runtime archive does not match its pinned SHA-256" >&2
        rm -f "$tmp"
        exit 3
    }
else
    echo "no SHA-256 pinned for linux-$arch; refusing to use an unverified archive" >&2
    rm -f "$tmp"
    exit 3
fi
mkdir -p "$DEST"
tar xzf "$tmp" -C "$DEST" --strip-components=1
rm -f "$tmp"
# The tarball ships symlinks; replace them with the file they point at, so a
# cached directory cannot be a chain of links into nothing.
if [ -L "$DEST/lib/libonnxruntime.so" ]; then
    real=$(readlink -f "$DEST/lib/libonnxruntime.so")
    cp -f "$real" "$DEST/lib/libonnxruntime.so.tmp" && mv -f "$DEST/lib/libonnxruntime.so.tmp" "$DEST/lib/libonnxruntime.so"
fi
if [ ! -s "$DEST/lib/libonnxruntime.so" ]; then
    echo "the ONNX Runtime archive did not produce lib/libonnxruntime.so" >&2
    exit 4
fi
abs_lib
