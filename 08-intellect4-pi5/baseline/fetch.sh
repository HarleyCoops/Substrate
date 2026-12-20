#!/usr/bin/env bash
# Run on a machine WITH network access. Makes a source archive of the pinned
# reference llama.cpp for a Pi that has no network. Copy both output files.
set -euo pipefail
cd "$(dirname "$0")"
. ./pin.sh
out=$(realpath -m "${1:-.}")
mkdir -p "$out"
work=$(mktemp -d "$out/fetch.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
git init -q "$work"
git -C "$work" fetch --depth=1 "$I4_LLAMA_URL" "$I4_LLAMA_REV"
test "$(git -C "$work" rev-parse FETCH_HEAD)" = "$I4_LLAMA_REV"
archive="$out/llama.cpp-$I4_LLAMA_REV.tar.gz"
git -C "$work" archive --format=tar.gz --prefix="llama.cpp-$I4_LLAMA_REV/" -o "$archive" FETCH_HEAD
(cd "$out" && sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256")
echo "Archive:  $archive"
echo "Checksum: $archive.sha256"
