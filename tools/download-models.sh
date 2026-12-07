#!/usr/bin/env bash
set -euo pipefail

REPO="AtomicChat/Inkling-2-Mini-GGUF"
BASE_URL="https://huggingface.co/${REPO}/resolve/main"
DFLASH2_BASE_URL="https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/resolve/main"
DIR="${INK_MODELS_DIR:-./models}"
VERIFY=0
PACK=0
DENSE="q8"
TARGETS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [TARGETS...] [--dir DIR] [--verify] [--pack] [--dense q8|q6|q4] [--list]

Download Inkling 2 Mini GGUFs from https://huggingface.co/${REPO}.
Defaults to downloading 'iq2_m' and 'dspark' into ${DIR} (override with --dir or INK_MODELS_DIR).

Targets:
  iq2_m      Inkling-2-Mini-AD-IQ2_M.gguf            (8.67 GB, recommended default)
  q4_k       Inkling-2-Mini-AD-Q4_K.gguf             (16.53 GB, higher precision)
  dspark     dspark-Inkling-2-Mini-Q8_0.gguf         (0.50 GB, stock DSpark drafter)
  dflash2    Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf  (0.54 GB, DFlash 2 drafter, highest precision)
  dflash2_q6 Inkling-2-Mini-DFlash2-Draft-Q6_K.gguf  (0.42 GB, compact Q6_K DFlash 2 drafter)
  dflash2_q4 Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf (0.30 GB, smallest raw DFlash 2 drafter)
  all        All models above (iq2_m, q4_k, dspark, dflash2)

Options:
  --dir DIR          Destination directory (default: ./models or \$INK_MODELS_DIR)
  --verify           Verify SHA-256 checksums after download (or on existing files)
  --pack             Build a kernel-order repacked .inkx sidecar for each downloaded model
                     (untouched .gguf keeps resume & --verify intact; auto-loaded by ink)
  --dense q8|q6|q4   Dense attention precision for --pack (implies --pack; default: q8):
                       q8: lossless Q8_0 repack (+5% decode, exact match)
                       q6: 6.5 bpw symmetric Q6 (+11.5% decode, near-lossless)
                       q4: 5.0 bpw asymmetric Q4_1 (+18% decode, fastest plain decode)
  --list             Print available files, sizes, and URLs and exit
  -h, --help         Show this help

Downloads resume automatically if interrupted. Set HF_TOKEN if needed.
EOF
}

file_meta() {
  # Prints: filename|size_bytes|sha256|base_url
  case "$1" in
    iq2_m)
      echo "Inkling-2-Mini-AD-IQ2_M.gguf|8665091680|7321d77bd62fb1b4ee620ec12e677a4b4b99668d083c1e6e350fd1c3376e29bf|${BASE_URL}"
      ;;
    q4_k)
      echo "Inkling-2-Mini-AD-Q4_K.gguf|16525559776|2bfc233e10925297cc79dffce5d9be4f2a2b43e499ea6a1bf03b9242867dce9e|${BASE_URL}"
      ;;
    dspark)
      echo "dspark-Inkling-2-Mini-Q8_0.gguf|503857696|f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992|${BASE_URL}"
      ;;
    dflash2)
      echo "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf|537695136|fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168|${DFLASH2_BASE_URL}"
      ;;
    dflash2_q6)
      echo "Inkling-2-Mini-DFlash2-Draft-Q6_K.gguf|417965472|ed06e27519972d512e4cf508c967b725f2bdff3040add50237fdee118a38f448|${DFLASH2_BASE_URL}"
      ;;
    dflash2_q4)
      echo "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf|299939232|204ea9aaaabee11331eaa7069aa4a422155f0d3284c2baa7cca5630ac2ebe100|${DFLASH2_BASE_URL}"
      ;;
    *)
      return 1
      ;;
  esac
}

file_size() {
  stat -f%z "$1" 2>/dev/null || stat -c%s "$1"
}

verify_sha256() {
  local path="$1" expected="$2" actual
  printf "Verifying SHA-256 of %s... " "$(basename "$path")"
  if command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$path" | awk '{print $1}')"
  else
    actual="$(sha256sum "$path" | awk '{print $1}')"
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "FAILED"
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    return 1
  fi
  echo "OK"
}

list_models() {
  local key name size sha base gb
  for key in iq2_m q4_k dspark dflash2 dflash2_q6 dflash2_q4; do
    IFS='|' read -r name size sha base <<< "$(file_meta "$key")"
    gb="$(awk -v s="$size" 'BEGIN { printf "%.2f", s / 1000000000 }')"
    printf "%-10s %-40s %6s GB  %s/%s\n" "$key" "$name" "$gb" "$base" "$name"
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    iq2_m|q4_k|dspark|dflash2|dflash2_q6|dflash2_q4)
      TARGETS+=("$1")
      shift
      ;;
    all)
      TARGETS+=(iq2_m q4_k dspark dflash2)
      shift
      ;;
    --dir)
      [[ $# -ge 2 ]] || { echo "error: --dir requires an argument" >&2; exit 2; }
      DIR="$2"
      shift 2
      ;;
    --verify)
      VERIFY=1
      shift
      ;;
    --pack)
      PACK=1
      shift
      ;;
    --dense)
      [[ $# -ge 2 ]] || { echo "error: --dense requires an argument (q8, q6, or q4)" >&2; exit 2; }
      case "$2" in
        q8|q6|q4) DENSE="$2"; PACK=1 ;;
        *) echo "error: --dense must be q8, q6, or q4 (got '$2')" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --list)
      list_models
      exit 0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=(iq2_m dspark)
fi

mkdir -p "$DIR"

# Deduplicate targets while preserving order
UNIQUE_TARGETS=()
for t in "${TARGETS[@]}"; do
  seen=0
  for u in "${UNIQUE_TARGETS[@]+"${UNIQUE_TARGETS[@]}"}"; do
    [[ "$u" == "$t" ]] && seen=1 && break
  done
  [[ $seen -eq 0 ]] && UNIQUE_TARGETS+=("$t")
done

CURL_AUTH=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  CURL_AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

for key in "${UNIQUE_TARGETS[@]}"; do
  IFS='|' read -r name expected_size expected_sha base_url <<< "$(file_meta "$key")"
  dest="${DIR}/${name}"
  part="${dest}.part"
  url="${base_url}/${name}?download=true"

  if [[ -f "$dest" ]]; then
    actual_size="$(file_size "$dest")"
    if [[ "$actual_size" == "$expected_size" ]]; then
      echo "Already downloaded: ${dest} (${actual_size} bytes)"
      if [[ $VERIFY -eq 1 ]]; then
        verify_sha256 "$dest" "$expected_sha"
      fi
      continue
    else
      echo "Existing file size mismatch for ${dest} (${actual_size} != ${expected_size}); moving to ${part} to resume/re-download"
      mv "$dest" "$part"
    fi
  fi

  echo "Downloading ${name} -> ${dest}"
  curl -fL -C - --retry 5 --retry-delay 2 --progress-bar \
    "${CURL_AUTH[@]+"${CURL_AUTH[@]}"}" \
    -o "$part" "$url"

  actual_size="$(file_size "$part")"
  if [[ "$actual_size" != "$expected_size" ]]; then
    echo "error: downloaded size mismatch for ${name} (${actual_size} != ${expected_size})" >&2
    exit 1
  fi

  mv "$part" "$dest"
  if [[ $VERIFY -eq 1 ]]; then
    verify_sha256 "$dest" "$expected_sha"
  fi
done

if [[ $PACK -eq 1 ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
  INK_CLI="${INK_BIN:-}"
  if [[ -z "$INK_CLI" ]]; then
    if [[ -x "${REPO_ROOT}/.build/release/ink-tool" ]]; then
      INK_CLI="${REPO_ROOT}/.build/release/ink-tool"
    elif command -v ink-tool >/dev/null 2>&1; then
      INK_CLI="$(command -v ink-tool)"
    elif [[ -f "${REPO_ROOT}/Package.swift" ]]; then
      echo "Building ink-tool (release)..."
      (cd "$REPO_ROOT" && swift build -c release --product ink-tool)
      INK_CLI="${REPO_ROOT}/.build/release/ink-tool"
    else
      echo "error: ink-tool not found (set INK_BIN or build with 'swift build -c release --product ink-tool')" >&2
      exit 1
    fi
  fi

  for key in "${UNIQUE_TARGETS[@]}"; do
    [[ "$key" == "dflash2_q4" ]] && continue
    IFS='|' read -r name _ _ _ <<< "$(file_meta "$key")"
    src="${DIR}/${name}"
    inkx="${src}.inkx"
    inkx_part="${inkx}.part"
    echo "Packing ${name} -> $(basename "$inkx") (dense=${DENSE})..."
    "$INK_CLI" pack "$src" --out "$inkx_part" --dense "$DENSE"
    mv "$inkx_part" "$inkx"
  done
fi

echo "Done. Models are in ${DIR}."
