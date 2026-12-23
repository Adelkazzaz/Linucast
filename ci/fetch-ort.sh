#!/bin/sh
# Fetch the ONNX Runtime build that Linucast links against.
#
#   lib=$(ci/fetch-ort.sh .ort)          # prints the directory ORT_LIB_LOCATION wants
#   ORT_LIB_LOCATION=$lib ORT_PREFER_DYNAMIC_LINK=1 cargo build --release
#
# Pinned by version and SHA-256: the same bytes every time, and a mismatch stops
# the build instead of quietly linking something else. The library itself is
# hashed too, not only the archive, because the directory this fills is cached
# between runs: a cache entry that holds the wrong file would otherwise be used
# forever without anybody looking at it. Nothing here runs at install time or at
# run time; the package carries the library.
set -eu

VERSION=1.32.0
SHA256_LINUX_X64=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
# The library inside onnxruntime-linux-x64-1.32.0/lib, 34824680 bytes.
SHA256_LIB_LINUX_X64=4213d6d8c42ac4754865849cb139d31fc39127db6a326babf90bbc81a6eb52fc
DEST="${1:-.ort}"

case "$(uname -m)" in
    x86_64|amd64)  arch=x64;     want=$SHA256_LINUX_X64; want_lib=$SHA256_LIB_LINUX_X64 ;;
    aarch64|arm64) arch=aarch64; want=${SHA256_LINUX_AARCH64:-}; want_lib=${SHA256_LIB_LINUX_AARCH64:-} ;;
    *) echo "no ONNX Runtime build pinned for $(uname -m)" >&2; exit 2 ;;
esac

# Always answer with an absolute path: the caller must not have to guess
# whether the script was given a relative directory, and a cache hit and a
# fresh fetch must return the same shape.
abs_lib() {
    (cd "$DEST/lib" && pwd)
}

# The file the loader will actually open. Checked by content, not by presence:
# a directory with the right names in it and the wrong bytes inside is worse
# than an empty one, because the build goes green and the package is broken.
lib_file() {
    for f in "$DEST/lib/libonnxruntime.so.1.32.0" "$DEST/lib/libonnxruntime.so.1" "$DEST/lib/libonnxruntime.so"; do
        if [ -f "$f" ] || [ -L "$f" ]; then
            echo "$(readlink -f "$f")"
            return 0
        fi
    done
    return 1
}

verify_lib() {
    if [ -z "${want_lib:-}" ]; then
        echo "no library SHA-256 pinned for linux-$arch; refusing to use it" >&2
        return 1
    fi
    f=$(lib_file) || { echo "no libonnxruntime in $DEST/lib" >&2; return 1; }
    got=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$got" != "$want_lib" ]; then
        echo "libonnxruntime.so in $DEST/lib is not the pinned build:" >&2
        echo "  want $want_lib" >&2
        echo "  got  $got ($(stat -c %s "$f" 2>/dev/null || echo '?') bytes, $f)" >&2
        return 1
    fi
    return 0
}

if [ -f "$DEST/lib/libonnxruntime.so" ]; then
    if verify_lib; then
        abs_lib
        exit 0
    fi
    echo "throwing away the cached $DEST and fetching the pinned archive again" >&2
    rm -rf "$DEST"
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
verify_lib || exit 5
abs_lib
