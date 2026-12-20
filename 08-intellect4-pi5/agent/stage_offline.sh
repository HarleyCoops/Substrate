#!/usr/bin/env bash
# Stage air-gapped aarch64 Python wheels and PrimeIntellect/INTELLECT-4 tokenizer
# onto the external 1 TB NVMe volume from a networked workstation, or verify
# SHA-256 checksums offline on the Raspberry Pi 5 (--verify-only).
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  # 1. On networked workstation (with Pi NVMe mounted at /mnt/nvme):
  ./08-intellect4-pi5/agent/stage_offline.sh /mnt/nvme/intellect4 [--py-ver 3.11]

  # 2. On air-gapped Raspberry Pi 5 (zero network):
  ./08-intellect4-pi5/agent/stage_offline.sh --verify-only /mnt/nvme/intellect4
EOF
}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VERIFY_ONLY=0
PY_VER="3.11"
DEST_ROOT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify-only)
            VERIFY_ONLY=1
            shift
            ;;
        --py-ver)
            PY_VER="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            if [[ -z "${DEST_ROOT}" ]]; then
                DEST_ROOT="$1"
                shift
            else
                echo "ERROR: Unexpected argument: $1" >&2
                usage >&2
                exit 1
            fi
            ;;
    esac
done

if [[ -z "${DEST_ROOT}" ]]; then
    usage >&2
    exit 1
fi

if [[ "${VERIFY_ONLY}" -eq 1 ]]; then
    MANIFEST="${DEST_ROOT}/SHA256SUMS"
    if [[ ! -f "${MANIFEST}" ]]; then
        echo "ERROR: Missing checksum manifest ${MANIFEST}" >&2
        exit 1
    fi
    echo "[stage_offline] Verifying SHA-256 manifest in ${DEST_ROOT} ..."
    (
        cd "${DEST_ROOT}"
        sha256sum -c SHA256SUMS
    )
    echo "[stage_offline] PASS: All staged offline wheels and tokenizer files verified."
    exit 0
fi

WHEELS_DIR="${DEST_ROOT}/wheels"
TOK_DIR="${DEST_ROOT}/tokenizer"
KV_DIR="${DEST_ROOT}/kv-sessions"
HF_BASE="https://huggingface.co/PrimeIntellect/INTELLECT-4/resolve/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57"

mkdir -p "${WHEELS_DIR}" "${TOK_DIR}" "${KV_DIR}"
for dir in "$WHEELS_DIR" "$TOK_DIR"; do
    if [[ -n "$(find "$dir" -mindepth 1 -print -quit)" ]]; then
        echo "ERROR: stage into empty wheels and tokenizer directories to avoid mixing revisions: $dir" >&2
        exit 1
    fi
done

# Raspberry Pi OS Bookworm (glibc 2.36) accepts older manylinux wheels too.
platforms=(--platform manylinux2014_aarch64)
for minor in {36..17}; do
    platforms+=(--platform "manylinux_2_${minor}_aarch64")
done
echo "[stage_offline] Downloading CPython ${PY_VER} wheels including all renderer dependencies ..."
target=("--only-binary=:all:" "${platforms[@]}" --implementation cp --python-version "$PY_VER")
python3 -m pip download --dest "$WHEELS_DIR" "${target[@]}" -r "$SCRIPT_DIR/requirements.txt"
python3 -m pip install --dry-run --ignore-installed --no-index --find-links "$WHEELS_DIR" \
    "${target[@]}" -r "$SCRIPT_DIR/requirements.txt"

echo "[stage_offline] Fetching frozen INTELLECT-4 tokenizer files ..."
while read -r digest fname; do
    curl --retry 3 -fsSL "$HF_BASE/$fname" -o "$TOK_DIR/$fname"
done < "$SCRIPT_DIR/tokenizer.sha256"
(cd "$TOK_DIR" && sha256sum -c "$SCRIPT_DIR/tokenizer.sha256")

echo "[stage_offline] Writing SHA256SUMS manifest in ${DEST_ROOT} ..."
(
    cd "${DEST_ROOT}"
    find wheels tokenizer -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS
)

echo "[stage_offline] Done. Staged files under ${DEST_ROOT}:"
echo "  wheels/      : $(find "${WHEELS_DIR}" -type f | wc -l) wheel archive(s)"
echo "  tokenizer/   : $(find "${TOK_DIR}" -type f | wc -l) tokenizer/config file(s)"
echo "  kv-sessions/ : ready for NVMe KV snapshots"
echo "  SHA256SUMS   : verified"
