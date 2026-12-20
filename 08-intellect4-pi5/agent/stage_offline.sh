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
MODEL_REPO="${INTELLECT4_HF_REPO:-PrimeIntellect/INTELLECT-4}"
RENDERERS_SPEC="${PRIME_RENDERERS_SPEC:-renderers}"
RENDERERS_GIT_FALLBACK="git+https://github.com/PrimeIntellect-ai/renderers.git"

mkdir -p "${WHEELS_DIR}" "${TOK_DIR}" "${KV_DIR}"

echo "[stage_offline] Downloading Linux aarch64 binary wheels (CPython ${PY_VER}) into ${WHEELS_DIR} ..."
python3 -m pip download \
    --dest "${WHEELS_DIR}" \
    --only-binary=:all: \
    --platform manylinux_2_28_aarch64 \
    --platform manylinux2014_aarch64 \
    --platform linux_aarch64 \
    --platform any \
    --implementation cp \
    --python-version "${PY_VER}" \
    tokenizers jinja2 MarkupSafe numpy matplotlib pillow cycler fonttools kiwisolver packaging pyparsing python-dateutil six

echo "[stage_offline] Staging PrimeIntellect-ai/renderers wheel into ${WHEELS_DIR} ..."
if ! python3 -m pip download --dest "${WHEELS_DIR}" --no-deps "${RENDERERS_SPEC}" 2>/dev/null; then
    python3 -m pip wheel --wheel-dir "${WHEELS_DIR}" --no-deps "${RENDERERS_GIT_FALLBACK}"
fi

echo "[stage_offline] Downloading ${MODEL_REPO} tokenizer and config metadata into ${TOK_DIR} ..."
HF_BASE="https://huggingface.co/${MODEL_REPO}/resolve/main"
REQUIRED_FILES=(
    "config.json"
    "tokenizer.json"
    "tokenizer_config.json"
)
OPTIONAL_FILES=(
    "special_tokens_map.json"
    "generation_config.json"
    "chat_template.jinja"
)

fetch_url() {
    local url="$1"
    local out="$2"
    local auth_args=()
    if [[ -n "${HF_TOKEN:-}" ]]; then
        auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi
    curl -fsSL "${auth_args[@]}" "${url}" -o "${out}"
}

for fname in "${REQUIRED_FILES[@]}"; do
    echo "  -> ${fname} (required)"
    fetch_url "${HF_BASE}/${fname}" "${TOK_DIR}/${fname}"
done

for fname in "${OPTIONAL_FILES[@]}"; do
    if fetch_url "${HF_BASE}/${fname}" "${TOK_DIR}/${fname}.tmp" 2>/dev/null; then
        mv "${TOK_DIR}/${fname}.tmp" "${TOK_DIR}/${fname}"
        echo "  -> ${fname} (optional, present)"
    else
        rm -f "${TOK_DIR}/${fname}.tmp"
        echo "  -> ${fname} (optional, not present upstream)"
    fi
done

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
