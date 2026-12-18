#!/bin/bash
# cuda/bench.sh: writing speed of Kimi K3.1 Pro under several settings, after ./setup-cuda.sh --no-serve.
# Each setting starts cuda/run-server.sh with its environment, waits for the model to load, sends three
# greedy completions (96 tokens each) and prints load time, prompt and writing speed and the first words.
#
#   cuda/bench.sh                     all settings below
#   cuda/bench.sh prefetch_exact      just one
cd "$(dirname "$0")/.."
R=${BENCH_DIR:-bench}; mkdir -p "$R"
PORT=8095
PROMPTS=("The history of the printing press began in"
         "Here is a detailed explanation of how a compiler turns source code into machine code. First,"
         "The history of the printing press began in the fifteenth century")

# environment for each setting, and extra server arguments
declare -A SETTINGS=(
  [stock_exact]="LLAMA_EXPERT_PREFETCH=0 LLAMA_EXPERT_TOP_P=0"
  [prefetch_exact]="LLAMA_EXPERT_TOP_P=0"
  [prefetch_topp07]="LLAMA_EXPERT_TOP_P=0.7"
  [gpu_exact]="LLAMA_EXPERT_TOP_P=0"
  [gpu_share25_exact]="LLAMA_EXPERT_TOP_P=0"
  [gpu_topp07]="LLAMA_EXPERT_TOP_P=0.7"
)
# the GPU path: experts computed on the GPU, with a 20 GB cache of them in the VRAM the other weights leave free;
# --moe-cache-cpu-share is the part of the cache misses the CPU computes instead of uploading
declare -A ARGS=(
  [gpu_exact]="--moe-cache-mib 20000 --moe-cache-cpu-share 0"
  [gpu_share25_exact]="--moe-cache-mib 20000 --moe-cache-cpu-share 0.25"
  [gpu_topp07]="--moe-cache-mib 20000 --moe-cache-cpu-share 0"
)
ORDER=(stock_exact prefetch_exact prefetch_topp07)
[[ $# -gt 0 ]] && ORDER=("$@")

run() {
  local name=$1 t0 pid
  t0=$(date +%s)
  env ${SETTINGS[$name]} cuda/run-server.sh ${ARGS[$name]:-} > "$R/srv_$name.log" 2>&1 &
  pid=$!
  until curl -sf "localhost:$PORT/health" >/dev/null; do
    kill -0 $pid 2>/dev/null || { echo "$name: server died"; tail -n 20 "$R/srv_$name.log"; return; }
    sleep 5
  done
  echo "$name: loaded in $(( $(date +%s) - t0 )) s; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  for p in "${PROMPTS[@]}"; do
    curl -s "localhost:$PORT/completion" -d "$(python3 -c 'import json,sys;print(json.dumps({"prompt":sys.argv[1],"n_predict":96,"temperature":0,"cache_prompt":False}))' "$p")" > "$R/out.json"
    python3 - "$name" "$R/out.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[2])); t = d["timings"]
print("  %s: prompt %d tok %.1f tok/s | wrote %d tok %.2f tok/s | %r" % (sys.argv[1], t["prompt_n"], t["prompt_per_second"],
      t["predicted_n"], t["predicted_per_second"], d["content"][:90]))
EOF
  done
  # a server still loading can ignore SIGTERM for a while
  kill $pid; for _ in $(seq 30); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
  grep -h "expert prefetch:" "$R/srv_$name.log" | tail -n 1   # printed when the server exits
}
for s in "${ORDER[@]}"; do run "$s"; done
echo ALLDONE
