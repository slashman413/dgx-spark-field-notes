# DGX Spark (GB10) field notes

Failure modes, error messages and fixes from an NVIDIA **DGX Spark / GB10** (Grace-Blackwell,
SM121, aarch64, CUDA 13, 128 GB unified memory) that serves local LLMs 24/7 with vLLM and SGLang
for a small fleet of coding agents.

Each note has the **exact error text** so search finds it, then the root cause and the fix that
worked. Versions are listed per note. GB10 software moves fast, so check the dates.

| # | Symptom (what you search for) | Engine |
|---|---|---|
| 1 | [`nvidia-smi` shows no memory usage on GB10](#1-nvidia-smi-shows-no-memory-usage) | any |
| 2 | [`no GPU memory for the KV cache under --mem-fraction-static` although you stopped the other model](#2-second-engine-fails-no-gpu-memory-for-the-kv-cache-right-after-you-stopped-the-other-model) | SGLang + docker vLLM |
| 3 | [One CPU core pinned at 100% while SGLang is idle](#3-one-cpu-core-at-100-while-sglang-is-idle) | SGLang |
| 4 | [NVFP4 checkpoint loads, but output is garbage / loops](#4-nvfp4-model-loads-but-output-is-garbage-or-loops) | SGLang |
| 5 | [DFlash and MTP can't both be enabled](#5-dflash-vs-mtp-speculative-decoding) | SGLang |
| 6 | [The OOM killer takes out the wrong process](#6-an-oom-kills-a-random-process-not-the-model-you-just-started) | any |
| 7 | [`EngineCore encountered a fatal error` / `illegal memory access` with 2+ requests](#7-enginecore-fatal-error-illegal-memory-access-under-concurrency) | vLLM |
| 8 | [Box reboots itself while loading a model](#8-the-box-reboots-itself-during-model-load) | any |
| 9 | [Ollama 8-concurrent throughput is no faster than 1 stream (`OLLAMA_NUM_PARALLEL`)](#9-ollama-8-concurrent-throughput-is-no-faster-than-a-single-stream) | Ollama |
| 10 | [Qwen3-4B throughput on GB10: vLLM vs llama.cpp vs Ollama](#10-qwen3-4b-on-gb10-vllm-vs-llamacpp-vs-ollama) | vLLM / llama.cpp / Ollama |
| 11 | [Qwen4-35B-A3B on one DGX Spark (GB10): SGLang vs Basalt](qwen4-35b-a3b/README.md) | SGLang / Basalt |

---

## 1. `nvidia-smi` shows no memory usage

**Symptom:** `nvidia-smi` shows `Not Supported` in the GPU `Memory-Usage` column, and querying
device framebuffer memory returns `[N/A]`, so you can't tell from the GPU header how much room
is left for another model (even though the `Processes` table still reports per-process GPU
memory usage in `MiB`, as used in notes 9 and 10):

```text
$ nvidia-smi
|   0  NVIDIA GB10                    On  |   0000000F:01:00.0 Off |                  N/A |
| N/A   33C    P0              9W /  N/A  | Not Supported          |      0%      Default |

$ nvidia-smi --query-gpu=memory.total,memory.used --format=csv
memory.total [MiB], memory.used [MiB]
[N/A], [N/A]
```

**Cause:** GB10 has no separate VRAM. CPU and GPU share a single unified LPDDR5X memory pool,
so `nvidia-smi` does not report a dedicated framebuffer total or used figure the way discrete
GPUs do—only per-process allocations in the `Processes` table.

**Fix:** read total and available memory from system tools such as `free` or `/proc/meminfo`:

```bash
free -h                      # "available" is your real headroom
grep -E 'MemTotal|MemAvailable' /proc/meminfo
watch -n2 'free -h; docker stats --no-stream --format "{{.Name}} {{.MemUsage}}"'
```

Plan with **~121 GiB usable**, not 128 GB. Everything else on the box comes out of the same pool:
desktop, docker, page cache, your agents.

## 2. Second engine fails: "no GPU memory for the KV cache" right after you stopped the other model

**Symptom** (SGLang):

```
ValueError: ... no GPU memory for the KV cache under --mem-fraction-static=0.75, raise above 0.896
```

This happens even though you just ran `docker stop` on the vLLM container that was holding memory.

**Cause: under review.** An earlier version of this note blamed Docker's restart policy. That was
wrong: Docker does not restart a container you stopped with `docker stop` until the Docker daemon
itself restarts. The error does mean that something held the memory when SGLang sized its KV cache,
but we have not yet reproduced what it was.

**Before you start the second engine:**

```bash
docker ps                                 # is the first container running again?
systemctl list-units --type=service | grep -iE 'vllm|sglang'   # does a unit own it?
grep MemAvailable /proc/meminfo           # has the memory come back?
```

If a systemd unit with `Restart=always` or a watchdog script owns the container, stop that first.
Start the second engine only after `MemAvailable` has recovered.

## 3. One CPU core at 100% while SGLang is idle

**Symptom:** with no requests in flight, `htop` shows one core pinned at 100%. Which core it is
changes after every restart.

**Cause:** with no work queued, the SGLang scheduler busy-loops its idle hook (a radix-tree sanity
check) instead of sleeping.

**Fix:** add `--sleep-on-idle` to the launch command. Measured on GB10: time-to-first-token and
decode speed did not change, and the core goes back to idle. Add it to every SGLang unit you
create.

## 4. NVFP4 model loads, but output is garbage or loops

**Symptom:** a Qwen 27B NVFP4 checkpoint loads without errors and decode looks fast (~57 tok/s),
but the text is degenerate, repetitive or nonsense.

**Cause:** the checkpoint was **compressed-tensors** NVFP4. In the SGLang image used here, that
FP4 load path fell back to unquantized weights and dropped the scales. The model "works" and
returns garbage. The fast tok/s number was measured on the broken load, which is why it looked
good.

**Fix:** use a **ModelOpt-FP4** export of the same model and pass `--quantization modelopt_fp4`.
After every engine change, check that the output is coherent, not just the tok/s.

## 5. DFlash vs MTP speculative decoding

`--speculative-algorithm` takes **one** value. DFlash and MTP can't be stacked. Notes from GB10:

- Base `pip install sglang` (0.5.16) had no DFlash. Use the `lmsysorg/sglang` container.
- DFlash needs the draft model that matches your target. Some drafts are gated on Hugging Face.
- The DFlash2 draft for a 27B model took only **~3.8 GB**, not a second full copy of the model.
- Measured, Qwen 27B NVFP4 (ModelOpt), single stream: **76 tok/s with DFlash vs 14.6 tok/s without (~5.2×)**,
  with coherent output, at `--mem-fraction-static 0.75` and 128K context, leaving ~8–12 GiB free on the host.

## 6. An OOM kills a random process, not the model you just started

**Symptom:** you load a second model, and a different process dies: ComfyUI, your agent server,
or the *first* model.

**Cause:** with one unified pool, the OOM killer (or `earlyoom`, if installed) picks a victim by
its own heuristics. The process that pushed memory over the limit is not necessarily the one it
kills.

**Fix:** budget memory **before** loading. Add up model weights + KV cache + other containers +
~10 GiB for the OS, and stop whatever doesn't fit. Free calculator for the sums:
[llm-calc](https://slashmantools.us/llm-calc/). Give every container
a hard limit (e.g. `--memory 110g`) so it fails cleanly instead of taking a neighbour down with it.

## 7. `EngineCore` fatal error / illegal memory access under concurrency

**Symptom** (vLLM v0.25, GB10):

```
EngineCore encountered a fatal error
torch.AcceleratorError: CUDA error: an illegal memory access was encountered
```

The scheduler dump shows ≥2 running requests and `scheduled_spec_decode_tokens`.

**Cause:** MTP speculative decoding + concurrent requests hit an illegal memory access on this version.
Long single-stream outputs crashed too (see [vLLM #40756](https://github.com/vllm-project/vllm/issues/40756)).

**Fix on v0.25:** remove `--speculative-config` and use batching instead. At `--max-num-seqs 4` we measured
**45.7 tok/s aggregate** against 14 tok/s for single-stream MTP, without the crashes.

### Retest on a newer nightly (2027-01-01): no crash

MTP ran for about 30 minutes at `num_speculative_tokens` 3 and again at 5, with 4 concurrent requests,
and did not crash. Each request had about 26k input tokens and 3,000 output tokens, which passes the
~26k total / 1,200 output point where the issue reports the crash.

| `num_speculative_tokens` | Output tok/s, all streams | Decode tok/s per stream (median) | Draft acceptance | Peak engine memory | Lowest MemAvailable | Requests ok / failed | Outcome |
|---:|---:|---:|---:|---:|---:|---:|---|
| 3 | 109.7 | 29.6 | 42.4% | 38,996 MiB | 21.4 GiB | 68 / 0 | [clean](logs/vllm-40756-2027-01-01/k3/) |
| 5 | 90.0 | 23.9 | 26.1% | 41,608 MiB | 18.6 GiB | 56 / 0 | [clean](logs/vllm-40756-2027-01-01/k5/) |

**What this does not show:** vLLM picked its Triton attention backend for this model, not FlashInfer.
Reports in the issue trace the crash to a FlashInfer buffer race, fixed in
[#64165](https://github.com/vllm-project/vllm/pull/64165). FlashInfer was only used for other kernels here
(GDN prefill, the MTP layer's MoE, sampling), so this run doesn't tell us whether the fix works. It is also a different model and vLLM version from the crash
above, and one 30-minute run per setting would miss a crash that takes days to appear.

- **Image:** `vllm/vllm-openai@sha256:4d78546766722235b0869b5e0132bd6e9a8dc5f2ee4469e7af2857a392fa5b20`
  (nightly, vLLM `0.36.0rc1.dev1215+gc314ea5e6`)
- **Model:** `Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16`, revision `b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef`
- **Attention backend** (from the startup log): `QWEN4_EXP_QSA_TRITON [kv_cache=fp8]` for the full-attention
  and MTP layers, `GDN_ATTN` for the 30 linear-attention layers
- **Flags:** `--gpu-memory-utilization 0.33 --max-model-len 32768 --max-num-seqs 16 --kv-cache-dtype fp8
  --engram-config '{"disk_offload":true}' --language-model-only --disable-flashinfer-autotune --trust-remote-code
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'` (then 5)
- **Load:** temperature 0, `ignore_eos`, 31 minutes per setting including the final requests. Output tok/s includes prefill time.
- **Watchdog:** set to stop the server if MemAvailable fell below 8 GiB, checked every 5 s. It never fired.
- **Swap:** other services shared the machine. Free swap fell to 1.87 GiB of 16 at k=3 and 0.02 GiB at k=5, which may
  have slowed the k=5 run.
- **Logs and scripts:** [logs/vllm-40756-2027-01-01/](logs/vllm-40756-2027-01-01/)

## 8. The box reboots itself during model load

**Symptom:** SSH drops in the middle of a deploy, and the machine comes back a few minutes later.
The previous boot's journal ends in an *orderly* shutdown:

```
watchdog[...]: loadavg 42 15 5 is higher than the given threshold 40 30 25!
shutting down the system because of error 253 = 'load average too high'
```

**Cause:** the watchdog daemon's software checks (load average, min-memory) treat a normal
weight load as a hang. Reading 20+ GB of weights spikes the load average and drives `MemFree`
toward zero, even though the page cache can be reclaimed.

**Fix:** disable the watchdog's software checks and keep only the hardware keepalive.

## 9. Ollama 8-concurrent throughput is no faster than a single stream

**Symptom:** sending 8 concurrent requests to Ollama on GB10 produces aggregate throughput no
better than a single stream, and time-to-first-token climbs into double-digit seconds.

Measured on Qwen3-4B (`Q4_K_M`, 512 prompt / 256 completion tokens, 5 measured runs after 3 warmups; both Ollama runs were measured with `OLLAMA_CONTEXT_LENGTH=4096`):

- **`OLLAMA_NUM_PARALLEL` unset (default):** `63.9` tok/s single-stream decode, `61.8` tok/s
  aggregate at 8 concurrent requests, `14628` ms median TTFT at 8 concurrent (`164` ms at 1), and
  `3,229` MiB GPU memory.
- **`OLLAMA_NUM_PARALLEL=8`:** `65.0` tok/s single-stream decode, `321.6` tok/s aggregate at 8
  concurrent requests, `1026` ms median TTFT at 8 concurrent (`171` ms at 1), and `7,341` MiB GPU
  memory.

Raising `OLLAMA_NUM_PARALLEL` to 8 parallel slots increased Ollama memory from 3,229 MiB to 7,341 MiB
(budget headroom with the [DGX Spark 128 GB model sizing guide](https://slashmantools.us/blog/dgx-spark-which-llms-fit-128gb/)).

**Cause:** without `OLLAMA_NUM_PARALLEL` explicitly set, Ollama serializes concurrent requests
behind a single slot on this setup instead of batching them across parallel slots.

**Fix:** set `OLLAMA_NUM_PARALLEL=8` and `OLLAMA_CONTEXT_LENGTH=4096` before starting `ollama serve`:

```bash
export OLLAMA_NUM_PARALLEL=8
export OLLAMA_CONTEXT_LENGTH=4096
ollama serve
```

If Ollama runs under systemd, add a drop-in with `systemctl edit ollama`:

```ini
[Service]
Environment="OLLAMA_NUM_PARALLEL=8"
Environment="OLLAMA_CONTEXT_LENGTH=4096"
```

**Versions (2026-12-27):** Driver `580.173.02` · CUDA `13.0` (`V13.0.88`) · Ollama `0.40.25` (snap rev 149; bundled llama-server build `22089e2be`) · llama.cpp `b13655` (`d7d27617a2f5446e45b6909e184168eed7f8b34e`, comparison baseline) · vLLM `0.35.0+5f81e324.dev` (`nvcr.io/nvidia/vllm:26.12-py3`, comparison baseline) · Model/quant: `Qwen/Qwen3-4B-GGUF` (`Qwen3-4B-Q4_K_M.gguf`).

Full breakdown: [Ollama `OLLAMA_NUM_PARALLEL` on GB10](https://slashmantools.us/blog/ollama-gb10-num-parallel/)
and [raw measurement data (`results.csv`)](https://slashmantools.us/gb10-measurements/2026-12-27/results.csv).

## 10. Qwen3-4B on GB10: vLLM vs llama.cpp vs Ollama

Measured on one GB10 (Qwen3-4B, 512 prompt tokens, 256 completion tokens, 3 warmup runs, 5 measured runs, 0 runs overlapping production traffic):

| Engine | Quant | Single-stream decode (tok/s) | 8-concurrent aggregate (tok/s) | TTFT c1 / c8 (ms) | Memory |
|---|---|---:|---:|---:|---:|
| vLLM | BF16 | 21.4 | 181.4 | 92 / 521 | 32,081 MiB |
| vLLM | AWQ | 66.4 | 386.5 | 98 / 509 | 29,221 MiB |
| llama.cpp (llama-server) | BF16 | 28.2 | 164.5 | 116 / 721 | 12,597 MiB |
| Ollama | BF16 | 28.2 | 156.8 | 153 / 1131 | 12,676 MiB |
| llama.cpp (llama-server) | Q8_0 | 48.7 | 264.9 | 118 / 647 | 8,963 MiB |
| Ollama | Q8_0 | 48.2 | 251.4 | 154 / 1017 | 9,041 MiB |
| llama.cpp (llama-server) | Q4_K_M | 65.9 | 342.8 | 125 / 743 | 7,263 MiB |
| Ollama | Q4_K_M | 65.0 | 321.6 | 171 / 1026 | 7,341 MiB |
| Ollama (OLLAMA_NUM_PARALLEL unset) | Q4_K_M | 63.9 | 61.8 | 164 / 14628 | 3,229 MiB |

vLLM's memory figure mostly reflects its preallocated KV-cache reservation (`gpu_memory_utilization=0.25`), not the model's true working set.

**Versions (2026-12-27):** Driver `580.173.02` · CUDA `13.0` (`V13.0.88`) · vLLM `0.35.0+5f81e324.dev` (`nvcr.io/nvidia/vllm:26.12-py3`) · llama.cpp `b13655` (`commit d7d27617a2f5446e45b6909e184168eed7f8b34e`, `CMAKE_CUDA_ARCHITECTURES=121`) · Ollama `0.40.25` (snap rev 149; bundled llama-server build `22089e2be`) · Models/quants: `Qwen/Qwen3-4B` (`BF16` safetensors, `Qwen3-4B-BF16.gguf`, `Qwen3-4B-Q8_0.gguf`), `Qwen/Qwen3-4B-GGUF` (`Qwen3-4B-Q4_K_M.gguf`), `Qwen/Qwen3-4B-AWQ` (`rev 74d4bd2bd4bff9cafc9345221320bffb08b406a3`, 4-bit AWQ).

Source: [raw measurement data (`results.csv`)](https://slashmantools.us/gb10-measurements/2026-12-27/results.csv) and sibling `*.log.txt` files (measured 2026-12-27, site repo commit `1319a08322bb6730782fae682e4b21ed0ef56d38`).

To run the vLLM rows yourself, see [vLLM on DGX Spark (GB10): Docker command, AWQ 4-bit quick run and memory use](https://slashmantools.us/blog/vllm-dgx-spark-gb10/).

Full write-ups: [Ollama vs vLLM on DGX Spark (GB10)](https://slashmantools.us/blog/dgx-spark-ollama-vs-vllm/), the [DGX Spark 128 GB model sizing guide](https://slashmantools.us/blog/dgx-spark-which-llms-fit-128gb/), and the [DGX Spark self-hosting guide (繁體中文)](https://slashmantools.us/zh-tw/blog/self-hosting-llm-dgx-spark-complete-guide/). For a larger MoE model benchmarked on the same GB10 (262K context, 1–5 streams), see [Qwen4-35B-A3B on one DGX Spark (GB10): SGLang vs Basalt](qwen4-35b-a3b/README.md).

---

## Want the whole setup instead of the fixes?

The **[DGX Spark dual-model deployment kit](https://slashmaster6.gumroad.com/l/bppdqp?utm_source=github&utm_medium=field-notes)** contains
the files behind these notes: systemd units with serialized model loading, a watchdog config that
won't reboot-loop, unified-memory budgeting formulas, and the full incident playbook in English
and 繁體中文.

The free [DGX Spark vLLM deployment guide](https://slashmantools.us/blog/dgx-spark-kit/) covers the measured benchmarks and
memory budgeting, and lists what the kit contains.

Hit something that isn't listed here? [Open an issue](../../issues) with the error text, and I'll
add it if I can reproduce it.

---

Notes are licensed [CC BY 4.0](LICENSE): share and adapt them with attribution.
Built by [@slashman413](https://github.com/slashman413) · [slashmantools.us](https://slashmantools.us/) · Another project: [Global Event Tracker](https://slashmantools.us/global-events-tracker/), daily world news on a 3D globe
