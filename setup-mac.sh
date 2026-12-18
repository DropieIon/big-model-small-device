#!/bin/bash
# setup-mac.sh: Flash Engine, DeepSeek-V4.1 (763B) in your Mac's menu bar, in one command.
#
#   ./setup-mac.sh                       check the tools, download the model (233 GB), build, install, open
#   ./setup-mac.sh --model PATH          use a model you already have (the …-00001-of-00005.gguf file)
#   ./setup-mac.sh -y                    answer yes to every question
#
# Safe to run again: downloads resume where they stopped, and finished steps are skipped.
set -euo pipefail
source "$(dirname "$0")/scripts/common.sh"

MODEL=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL=$2; shift 2 ;;
        -y|--yes) YES=1; shift ;;
        -h|--help) sed -n 2,8p "$0"; exit 0 ;;
        *) die "Unknown option: $1 (see ./setup-mac.sh --help)" ;;
    esac
done

HF=https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/main/UD-IQ1_S
DIR=$ROOT/models/dsv41/UD-IQ1_S
NAME=DeepSeek-V4.1-Flash-1017-UD-IQ1_S
SIZES=(5780868 49120285248 48899707008 24358544704 110595290592)   # bytes of the 5 files

title "Flash Engine: DeepSeek-V4.1 (763B) in your Mac's menu bar"

step "1/4  Checking your Mac"
need_apple_silicon
ram=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if (( ram < 32 )); then
    warn "This Mac has $ram GB of RAM. It was built and measured on 32 GB; with less it may be very slow or fail."
    ask "Continue anyway?" || exit 1
fi
need_clt
need_cmake

step "2/4  The model (DeepSeek-V4.1-Flash, 1-bit, 233 GB in 5 files)"
if [[ -n $MODEL ]]; then
    [[ -f $MODEL ]] || die "No such file: $MODEL"
    MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")
    ok "using $MODEL"
else
    MODEL=$DIR/$NAME-00001-of-00005.gguf
    missing=0
    for i in 1 2 3 4 5; do
        f=$DIR/$NAME-0000$i-of-00005.gguf
        have=$( [[ -f $f ]] && stat -f%z "$f" || echo 0 )
        missing=$(( missing + ${SIZES[$((i-1))]} - have ))
    done
    if (( missing == 0 )); then
        ok "already downloaded: $DIR"
    else
        need=$(( missing / 1000000000 + 5 ))
        mkdir -p "$DIR"
        free=$(free_gb "$DIR")
        info "Still to download: $(( missing / 1000000000 )) GB from Hugging Face (unsloth/DeepSeek-V4.1-Flash-1017-GGUF)."
        info "Free space here: $free GB. At 50 MB/s this takes about $(( missing / 50000000 / 3600 + 1 )) h; you can stop and rerun, it resumes."
        (( free >= need )) || die "Not enough free space: need about $need GB. Free some space, or use --model with a copy on another disk."
        ask "Download it now?" || die "No model, nothing to run. Rerun later, or pass --model PATH."
        for i in 1 2 3 4 5; do
            f=$NAME-0000$i-of-00005.gguf
            if [[ -f $DIR/$f && $(stat -f%z "$DIR/$f") == "${SIZES[$((i-1))]}" ]]; then ok "$f"; continue; fi
            info "$f ($(( ${SIZES[$((i-1))]} / 1000000000 )) GB)"
            curl -fL -C - --retry 10 --retry-delay 5 --progress-bar -o "$DIR/$f" "$HF/$f" \
                || die "Download stopped. Run ./setup-mac.sh again to resume."
            [[ $(stat -f%z "$DIR/$f") == "${SIZES[$((i-1))]}" ]] || die "$f has the wrong size; run again to resume."
            ok "$f"
        done
    fi
fi

step "3/4  Building Flash Engine (the first build takes a few minutes)"
if pgrep -xq FlashEngine; then
    info "Flash Engine is running; it will be closed and replaced."
fi
MODEL="$MODEL" "$ROOT/metal/mac/build-app.sh" 2>&1 | grep -E "^(built|installed):" | sed 's/^/    /' \
    || die "The build failed. The details are in build_app/build.log."
ok "installed in /Applications"

step "4/4  Starting it"
open "/Applications/Flash Engine.app"
ok "Flash Engine is in your menu bar (a chip with a brain). Loading the model takes about a minute."

cat <<EOF

${B}Done.${N} How to use it:
  • ${B}Left-click${N} the menu bar icon: speed, memory, heat and settings.
  • ${B}Right-click${N} it: Open Chat in Browser, Copy API URL, Stop, Quit.
  • From code, any OpenAI client: base URL ${B}http://127.0.0.1:8095/v1${N}, model ${B}deepseek-v4.1-flash${N}.

EOF
