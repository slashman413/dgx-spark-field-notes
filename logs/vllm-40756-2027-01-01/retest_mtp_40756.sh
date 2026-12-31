#!/bin/bash
# Soak retest for vllm-project/vllm#40756 on GB10. Server flags are those of run_qwen35b_vllm_bench.sh
# (task 0bad37b9), with --max-model-len 32768, the image pinned by digest and num_speculative_tokens=$1.
# 4 workers send ~26k-token prompts back to back (max_tokens 3000) for DUR seconds, then drain.
set -u
K=$1; OUT=$2; DUR=${DUR:-1800}; WORDS=${WORDS:?}; MAXTOK=${MAXTOK:-3000}
IMG=vllm/vllm-openai@sha256:4d78546766722235b0869b5e0132bd6e9a8dc5f2ee4469e7af2857a392fa5b20
MD=Qwen4-35B-A3B-AWQ-W4A16; NAME=vllm-retest; U=http://127.0.0.1:8010
HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"; L=$OUT/run.log; : >"$L"; rm -f "$OUT/watchdog.stop"
log(){ echo "### [$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
ARGS=(/models/$MD --served-model-name qwen4-35b-a3b --trust-remote-code --language-model-only --disable-flashinfer-autotune
 --gpu-memory-utilization 0.33 --max-model-len 32768 --max-num-seqs 16 --host 0.0.0.0 --port 8000
 --engram-config '{"disk_offload":true}' --kv-cache-dtype fp8
 --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K}")
log "image: $IMG"
log "model: Mohammed-nabulsi/$MD revision $(head -1 $HOME/models/vllm-bench/$MD/.cache/huggingface/download/config.json.metadata)"
log "server args: ${ARGS[*]}"
log "load: 4 workers, $WORDS filler words, max_tokens $MAXTOK, temperature 0, ignore_eos, no new requests after ${DUR}s"
uname -srm >>"$L"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >>"$L"; free -m >>"$L"
docker rm -f $NAME >/dev/null 2>&1
docker run -d --name $NAME --gpus all --shm-size=8g -p 127.0.0.1:8010:8000 -v $HOME/models/vllm-bench:/models "$IMG" "${ARGS[@]}" >>"$L" 2>&1 || { log "docker run failed"; exit 1; }
up(){ [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" = true ]; }
# watchdog + sampler, every 5 s
( echo "utc,mem_available_kb,swap_free_kb,nvidia_smi_compute_apps"
  while up; do
   A=$(awk '/MemAvailable/{print $2}' /proc/meminfo); S=$(awk '/SwapFree/{print $2}' /proc/meminfo)
   echo "$(date -u +%FT%TZ),$A,$S,$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr ',\n' ' ;')"
   if [ "$A" -lt 8388608 ]; then echo "$(date -u +%FT%TZ) MemAvailable=${A}kB" >"$OUT/watchdog.stop"; log "WATCHDOG STOP: MemAvailable=${A}kB < 8 GiB"; docker stop $NAME >/dev/null; break; fi
   sleep 5; done ) >"$OUT/mem-samples.csv" & 
SP=$!
finish(){ # $1 = client outcome
  log "container state before stop: $(docker inspect -f 'status={{.State.Status}} exit={{.State.ExitCode}} oomkilled={{.State.OOMKilled}} finished={{.State.FinishedAt}}' $NAME)"
  docker logs $NAME >"$OUT/server-full.log" 2>&1
  if [ -f "$OUT/watchdog.stop" ]; then O="watchdog stop"; elif grep -qE 'EngineCore encountered a fatal error|AcceleratorError|illegal memory access|EngineDeadError|Segmentation fault' "$OUT/server-full.log"; then O=crash; elif ! up; then O="crash (container exited)"; else O="$1"; fi
  docker stop -t 30 $NAME >/dev/null 2>&1; log "container state after stop: $(docker inspect -f 'exit={{.State.ExitCode}}' $NAME)"
  docker logs $NAME >"$OUT/server-full.log" 2>&1; docker rm $NAME >/dev/null; wait $SP
  log "OUTCOME: $O"; echo "$O" >"$OUT/outcome.txt"; free -m >>"$L"; }
T0=$(date +%s); ok=0
while up && [ $(( $(date +%s)-T0 )) -lt 900 ]; do curl -sf $U/health >/dev/null && { ok=1; break; }; sleep 2; done
[ $ok = 1 ] || { finish "startup failure"; exit 1; }
log "health ok after $(( $(date +%s)-T0 ))s"
docker logs $NAME 2>&1 | grep -E 'version 0|Backends selected|attention \||KV cache size|Free memory on device' | tee -a "$L"
curl -s $U/metrics >"$OUT/metrics-start.txt"; S0=$(date +%s); log "LOAD START"
worker(){ f=0; while [ $(( $(date +%s)-S0 )) -lt $DUR ] && up; do
   if python3 "$HERE/bench_openai_qwen4.py" $U qwen4-35b-a3b $WORDS 1 $MAXTOK "$OUT/requests-w$1.jsonl" w$1 >>"$OUT/client-w$1.log" 2>&1; then f=0; else echo "$(date -u +%FT%TZ) w$1 request failed" >>"$OUT/client-errors.log"; f=$((f+1)); [ $f -ge 3 ] && break; sleep 3; fi; done; }
P=(); for w in 1 2 3 4; do worker $w & P+=($!); done
( while up; do echo "@ $(date -u +%FT%TZ)"; curl -s -m 5 $U/metrics | grep -E '^vllm:(spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total|generation_tokens_total|num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total)'; sleep 15; done ) >"$OUT/metrics-series.txt" & MP=$!
wait "${P[@]}"; S1=$(date +%s); log "LOAD END after $((S1-S0))s; requests completed: $(cat "$OUT"/requests-w*.jsonl 2>/dev/null | wc -l); failed: $(cat "$OUT/client-errors.log" 2>/dev/null | wc -l)"
up && curl -s -m 5 $U/metrics >"$OUT/metrics-end.txt"
kill $MP 2>/dev/null; finish clean
