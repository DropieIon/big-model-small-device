#!/bin/bash
# setup-cuda.sh: Kimi K3.1 Pro (2.8T parameters, 593 GB at 1 bit) on one NVIDIA GPU, in one command.
# Run it on a Linux machine with an 80 GB GPU (e.g. a rented A100 80GB pod), from a clone of this repo.
#
#   ./setup-cuda.sh                    check the machine, download the model, build llama.cpp for CUDA, start the server
#   ./setup-cuda.sh --dir PATH         where the model goes (default: models/kimi-k31 in this folder). Must be a local
#                                      NVMe disk: a network volume (RunPod's /workspace can be one) is many times slower.
#   ./setup-cuda.sh --repo ORG/REPO --quant FOLDER   another GGUF (default: KarLexAI/Kimi-K3.1-Pro-GGUF, KLX-IQ1_S)
#   ./setup-cuda.sh --ctx N            context size (default 8192)
#   ./setup-cuda.sh --gpu-layers N     also keep the experts of the last N layers on the GPU (default 0; ~5.9 GB each)
#   ./setup-cuda.sh --exact            all 16 experts per token (default: expert top-p 0.7, faster, slightly lossy)
#   ./setup-cuda.sh --no-serve         stop after the build
#   ./setup-cuda.sh -y                 answer yes to every question
#
# Safe to run again: the download resumes and finished steps are skipped.
set -euo pipefail
source "$(dirname "$0")/scripts/common.sh"

REPO=KarLexAI/Kimi-K3.1-Pro-GGUF QUANT=KLX-IQ1_S DIR="" CTX=8192 GPU_LAYERS=0 EXACT=0 SERVE=1
while [[ $# -gt 0 ]]; do
    case $1 in
        --dir) DIR=$2; shift 2 ;;
        --repo) REPO=$2; shift 2 ;;
        --quant) QUANT=$2; shift 2 ;;
        --ctx) CTX=$2; shift 2 ;;
        --gpu-layers) GPU_LAYERS=$2; shift 2 ;;
        --exact) EXACT=1; shift ;;
        --no-serve) SERVE=0; shift ;;
        -y|--yes) YES=1; shift ;;
        -h|--help) sed -n 2,15p "$0"; exit 0 ;;
        *) die "Unknown option: $1 (see ./setup-cuda.sh --help)" ;;
    esac
done
[[ -n $DIR ]] || DIR=$ROOT/models/kimi-k31
if [[ $(findmnt -no FSTYPE -T "$(dirname "$DIR")" 2>/dev/null) =~ ^(fuse|nfs|cifs) ]]; then
    warn "$DIR is on a network filesystem: expect very slow loads and writing. Use a local disk (--dir)."
fi

title "Kimi K3.1 Pro (2.8T) on one NVIDIA GPU"

step "1/4  Checking this machine"
[[ $(uname -s) == Linux ]] || die "This script is for Linux with an NVIDIA GPU (on a Mac, use ./setup-mac.sh)."
command -v nvidia-smi >/dev/null || die "No NVIDIA driver (nvidia-smi not found)."
GPU=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1)
VRAM_GB=$(( $(cut -d, -f2 <<<"$GPU" | tr -d ' ') / 1024 ))
ARCH=$(cut -d, -f3 <<<"$GPU" | tr -d ' .')
ok "GPU: $(cut -d, -f1 <<<"$GPU"), $VRAM_GB GB, compute $ARCH"
(( VRAM_GB >= 75 )) || warn "The model's non-expert half (49 GB) plus the cache needs an 80 GB GPU; with $VRAM_GB GB it will not fit."
# a container sees the host's CPUs and RAM in nproc and /proc/meminfo; its own share is in the cgroup limits
cg_cpus() {
    local q p
    if [[ -f /sys/fs/cgroup/cpu.max ]]; then read -r q p < /sys/fs/cgroup/cpu.max
    else q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -1); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo 100000); fi
    if [[ $q =~ ^[0-9]+$ ]] && (( q > 0 )); then echo $(( (q + p - 1) / p )); else nproc; fi
}
cg_ram_gb() {
    local m host=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
    m=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo max)
    if [[ $m =~ ^[0-9]+$ ]] && (( m / 1073741824 < host )); then echo $(( m / 1073741824 )); else echo "$host"; fi
}
RAM_GB=$(cg_ram_gb)
CPUS=$(cg_cpus); (( CPUS <= $(nproc) )) || CPUS=$(nproc)
ok "$CPUS CPUs, $RAM_GB GB RAM (the RAM caches experts: more is faster)"

export PATH="/usr/local/cuda/bin:$PATH"
command -v nvcc >/dev/null || die "No CUDA compiler (nvcc). Use a CUDA *devel* image, e.g. runpod/pytorch:…-devel."
ok "$(nvcc --version | grep -o 'release [0-9.]*')"

# cmake and the Hugging Face downloader in .tools/ (nothing system-wide)
if [[ ! -x $TOOLS/bin/pip ]]; then
    python3 -m venv "$TOOLS" >/dev/null 2>&1 || {
        info "installing python3-venv…"
        { apt-get update -qq && apt-get install -y -qq python3-venv; } >/dev/null || die "Could not install python3-venv."
        python3 -m venv "$TOOLS"; }
fi
command -v cmake >/dev/null || "$TOOLS/bin/pip" install -q --disable-pip-version-check cmake || die "Could not install cmake."
command -v hf >/dev/null || "$TOOLS/bin/pip" install -q --disable-pip-version-check "huggingface_hub[hf_xet]" \
    || die "Could not install the Hugging Face downloader."
ok "$(cmake --version | head -1), hf $(hf version 2>/dev/null | grep -oE '[0-9.]+' | head -1)"

step "2/4  The model ($REPO, $QUANT)"
# file names and sizes from the Hugging Face API
LIST=$(curl -fsSL "https://huggingface.co/api/models/$REPO/tree/main/$QUANT" | python3 -c '
import json,sys
for f in json.load(sys.stdin):
    if f["path"].endswith(".gguf"): print(f["path"], f["size"])') || die "Could not list $REPO/$QUANT on Hugging Face."
TOTAL=0 HAVE=0
while read -r p s; do
    TOTAL=$((TOTAL + s))
    [[ -f $DIR/$p ]] && HAVE=$((HAVE + $(stat -c%s "$DIR/$p")))
done <<<"$LIST"
FIRST=$DIR/$(head -1 <<<"$LIST" | cut -d' ' -f1)
if (( HAVE == TOTAL )); then
    ok "already downloaded: $DIR/$QUANT ($((TOTAL / 1000000000)) GB)"
else
    mkdir -p "$DIR"
    LEFT=$(( (TOTAL - HAVE) / 1000000000 )) FREE=$(free_gb "$DIR")
    info "Still to download: $LEFT GB of $((TOTAL / 1000000000)) GB into $DIR. Free space there: $FREE GB."
    (( FREE >= LEFT + 5 )) || die "Not enough space: make the pod's volume disk bigger (≥ $((TOTAL / 1000000000 + 20)) GB) or use --dir."
    ask "Download it now?" || die "No model, nothing to run."
    HF_XET_HIGH_PERFORMANCE=1 hf download "$REPO" --include "$QUANT/*.gguf" --local-dir "$DIR" \
        || die "Download stopped. Run ./setup-cuda.sh again to resume."
    while read -r p s; do
        [[ $(stat -c%s "$DIR/$p") == "$s" ]] || die "$p has the wrong size; run again to resume."
    done <<<"$LIST"
    ok "downloaded"
fi

step "3/4  Building llama.cpp for CUDA (sm_$ARCH; the first build takes ~10 minutes)"
BD=$ROOT/build_cuda
HF_UI_VERSION=b12431 cmake -S "$ROOT" -B "$BD" -DCMAKE_BUILD_TYPE=Release -DBIGLLM_ENGINE=OFF -DBIGLLM_LLAMACPP=ON \
    -DBIGLLM_WEB_UI=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DLLAMA_OPENSSL=OFF > "$BD.configure.log" 2>&1 \
    || { tail -30 "$BD.configure.log"; die "Configure failed (details: build_cuda.configure.log)."; }
cmake --build "$BD" -j "$CPUS" --target llama-server llama-completion llama-bench > "$BD.log" 2>&1 \
    || { grep -E "error" "$BD.log" | head -10; die "The build failed (details: build_cuda.log)."; }
ok "built: build_cuda/llama/server/llama-server"

# Placement: everything but the routed experts (attention, shared experts, embeddings: 49 GB) on the GPU;
# the routed experts (544 GB) stay in the model files and are read through the page cache, with the
# expert prefetcher (third_party/README.md) pulling each layer's chosen experts in as soon as they're known.
# The model must be on a local disk: on a network volume, reads through the page cache crawl (cuda/README.md).
LAYERS=93
# The routed experts are computed on the GPU: llama.cpp's MoE cache keeps the most used ones in the VRAM the other
# weights leave free and uploads the rest for each token (measured 0.8 tok/s on an A100, against 0.14-0.42 with the
# experts computed on the CPU; see cuda/README.md).
CACHE_MIB=$(( VRAM_GB > 60 ? (VRAM_GB - 60) * 1024 : 0 ))
ARGS=(-m "$FIRST" -ngl 99 --n-cpu-moe $((LAYERS - GPU_LAYERS)) --moe-cache-mib $CACHE_MIB --moe-cache-cpu-share 0 -c "$CTX" -t $(( CPUS > 4 ? CPUS - 1 : CPUS )) --poll 0
      -b 4096 -ub 4096 --jinja --host 0.0.0.0 --port 8095 --alias kimi-k3.1-pro)
export LLAMA_EXPERT_TOP_P=${LLAMA_EXPERT_TOP_P:-$( (( EXACT )) && echo 0 || echo 0.7 )}
export LLAMA_EXPERT_PREFETCH_THREADS=${LLAMA_EXPERT_PREFETCH_THREADS:-16}

cat > "$ROOT/cuda/run-server.sh" <<EOF
#!/bin/bash
# written by setup-cuda.sh: starts the server again with the same settings
# defaults; set them in the environment to override
export LLAMA_EXPERT_TOP_P=\${LLAMA_EXPERT_TOP_P:-$LLAMA_EXPERT_TOP_P} LLAMA_EXPERT_PREFETCH_THREADS=\${LLAMA_EXPERT_PREFETCH_THREADS:-$LLAMA_EXPERT_PREFETCH_THREADS}
exec "$BD/llama/server/llama-server" $(printf '%q ' "${ARGS[@]}") "\$@"
EOF
chmod +x "$ROOT/cuda/run-server.sh"

if (( ! SERVE )); then
    ok "done; start it with cuda/run-server.sh"; exit 0
fi

step "4/4  Starting the server (loading takes a few minutes)"
cat <<EOF

    API: ${B}http://<this machine>:8095/v1${N}, model ${B}kimi-k3.1-pro${N} (on RunPod, expose HTTP port 8095;
    the URL is https://<pod id>-8095.proxy.runpod.net). Browser chat at the same address. Ctrl-C stops it;
    cuda/run-server.sh starts it again.

EOF
exec "$ROOT/cuda/run-server.sh"
