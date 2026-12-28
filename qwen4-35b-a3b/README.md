# Qwen4-35B-A3B on one DGX Spark (GB10): SGLang vs Basalt

Measured same-machine comparison of **SGLang** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`, lossless profile) vs **Basalt** (`jesdga/Qwen4-35B-A3B-Basalt`, `Qwen4-35B-A3B-NVFP4.basalt`) serving `qwen4-35b-a3b` at **262,144 context** and up to **5 concurrent streams** on a single **NVIDIA DGX Spark (GB10, 128 GB unified memory)**.

Both engines ran the exact same benchmark script ([`bench_qwen4.py`](bench_qwen4.py)) on the same day (`2026-12-25`). Raw JSON outputs are committed alongside this note ([`bench-qwen4.json`](bench-qwen4.json) for SGLang, [`bench-basalt.json`](bench-basalt.json) for Basalt), and the 18-case table below is generated directly from those files by [`make_table.py`](make_table.py).

## 18-case benchmark comparison (SGLang vs Basalt)

Generated verbatim by `python3 -I qwen4-35b-a3b/make_table.py` (`max_tokens=512`, `ignore_eos=True`, 1 warm-up + median of 3 measured repetitions per case):

<!-- BEGIN GENERATED TABLE -->
| # | Prompt | Thinking | Conc | SGLang per-req (tok/s) | Basalt per-req (tok/s) | Per-req speedup | SGLang agg (tok/s) | Basalt agg (tok/s) | SGLang TTFT (s) | Basalt TTFT (s) | Reps / OK |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | code | off | 1 | 63.0 | 167.8 | 2.66× | 61.5 | 157.8 | 0.22 | 0.20 | 3 / pass |
| 2 | code | off | 2 | 56.8 | 117.7 | 2.07× | 105.4 | 196.1 | 0.25 | 0.50 | 3 / pass |
| 3 | code | off | 3 | 54.7 | 90.8 | 1.66× | 152.4 | 239.9 | 0.26 | 0.40 | 3 / pass |
| 4 | code | off | 4 | 46.8 | 78.4 | 1.68× | 174.4 | 279.0 | 0.28 | 0.52 | 3 / pass |
| 5 | code | off | 5 | 51.2 | 70.1 | 1.37× | 148.5 | 305.8 | 2.13 | 0.76 | 3 / pass |
| 6 | prose | off | 1 | 28.6 | 81.1 | 2.83× | 28.3 | 78.8 | 0.22 | 0.19 | 3 / pass |
| 7 | prose | off | 2 | 28.1 | 65.1 | 2.32× | 54.5 | 123.4 | 0.35 | 0.31 | 3 / pass |
| 8 | prose | off | 3 | 29.9 | 56.2 | 1.88× | 86.6 | 157.5 | 0.22 | 0.40 | 3 / pass |
| 9 | prose | off | 4 | 27.2 | 48.8 | 1.79× | 105.9 | 181.7 | 0.21 | 0.55 | 3 / pass |
| 10 | prose | off | 5 | 24.5 | 43.9 | 1.79× | 117.1 | 202.5 | 0.26 | 0.76 | 3 / pass |
| 11 | zh | off | 1 | 32.5 | 65.3 | 2.01× | 32.3 | 64.0 | 0.12 | 0.18 | 3 / pass |
| 12 | zh | off | 2 | 27.1 | 55.8 | 2.06× | 53.5 | 108.0 | 0.18 | 0.30 | 3 / pass |
| 13 | zh | off | 3 | 24.7 | 47.2 | 1.91× | 73.0 | 135.2 | 0.19 | 0.41 | 3 / pass |
| 14 | zh | off | 4 | 22.9 | 42.0 | 1.83× | 89.8 | 158.7 | 0.23 | 0.50 | 3 / pass |
| 15 | zh | off | 5 | 21.0 | 40.2 | 1.91× | 100.6 | 177.6 | 0.23 | 0.64 | 3 / pass |
| 16 | code | on | 1 | 64.0 | 131.4 | 2.05× | 63.1 | 125.6 | 0.12 | 0.19 | 3 / pass |
| 17 | prose | on | 1 | 39.9 | 89.1 | 2.23× | 39.6 | 86.5 | 0.13 | 0.18 | 3 / pass |
| 18 | zh | on | 1 | 61.1 | 91.9 | 1.50× | 60.4 | 89.2 | 0.12 | 0.18 | 3 / pass |
<!-- END GENERATED TABLE -->

**The two engines were not tested under matched load.** SGLang was also serving an unrelated agent session with 60K-80K-token prompts during rows 1-7, so the speedups in those rows (including 2.66× and 2.83×) are not clean. Rows 8-18 had no overlapping SGLang traffic; the eight thinking-off rows among them (8-15) show 1.79×-2.06× per request. See [caveats](#caveats-and-what-was-not-tested).

Metric definitions from [`bench_qwen4.py`](bench_qwen4.py):
- **per-req (tok/s):** median across 3 repetitions of mean per-request decode rate `(completion_tokens - 1) / (t_last - t_first)` across the `conc` concurrent streams.
- **agg (tok/s):** median across 3 repetitions of `sum(completion_tokens) / wall_time` across all concurrent streams.
- **TTFT (s):** median across 3 repetitions of mean `t_first - t_0` in seconds (short prompt end-to-end latency; standalone prefill tok/s was not measured by `bench_qwen4.py`).
- **Reps / OK:** repetitions recorded and whether every stream in every repetition succeeded (`ok: true` for all 18/18 cases on both engines).

### Functional canary & 209K long-context checks (same runs)

Both engines were also checked with the same 5-case functional canary and a 209K-token needle-in-a-haystack probe at `max_model_len = 262144`:

| Check | SGLang | Basalt |
|---|---|---|
| Canary (`thinking_on`, `thinking_off`, `tool`, `image`, `long_66k` at 66,044 prompt tokens) | 5/5 PASS | 5/5 PASS |
| 209K needle probe (`209,052` prompt tokens, recall `MARIGOLD-7Q`) | PASS (`65.3 s` wall) | PASS (`46.6 s` wall) |
| Cold start to `/health` 200 | Several minutes (weights + JIT + CUDA graphs) | ~23 s |
| Unified-memory footprint (121 GiB OS-usable pool) | `--mem-fraction-static 0.70`; left ~15 GiB host `MemAvailable` idle (≥13 GiB under 5-stream bench) | `24.8 GiB` (`25,411 MiB`) idle net delta; per-process `nvidia-smi` `20,963 MiB` idle → `21,661 MiB` post-bench |

## Basalt configuration and systemd unit (sanitized)

The files below are the deployed Basalt configuration and user systemd unit, included verbatim after sanitizing local paths, key file path, and bind address (`conversation-cache-dir` replaced with `<CACHE_DIR>/basalt/conv`, `--api-key-file` path replaced with `<PATH_TO_API_KEY_FILE>`, `PATH` user bin replaced with `%h/.local/bin`, and `server.host` set to `127.0.0.1` instead of binding all interfaces).

### `basalt_config.json`

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4-35b-a3b",
      "gpu": 0,
      "kv": "int8",
      "max-context": 262144,
      "max-running": 5,
      "ple-io": "direct",
      "resident-budget-gib": 0.5,
      "vision": "dynamic",
      "conversation-cache-mib": 4096,
      "conversation-cache-disk-mib": 65536,
      "conversation-cache-dir": "<CACHE_DIR>/basalt/conv"
    }
  ],
  "server": { "host": "127.0.0.1", "port": 8001 }
}
```

Key settings:
- `"ple-io": "direct"` reads the 10.7 GiB PLE n-gram table directly from NVMe instead of keeping it resident in unified RAM.
- `"resident-budget-gib": 0.5` keeps the pinned complement cache at 0.50 GiB (verified in startup logs: `mapped pinned cache complement ready: resident 0.50 GiB`) with all 10,240 routed expert slots on the GPU side, avoiding a 17.5 GB duplicate mirror.
- `"kv": "int8"` + `"max-context": 262144` + `"max-running": 5` fits 5 concurrent streams at 256K context inside ~25 GiB net memory delta.

### `basalt-qwen4.service` (`~/.config/systemd/user/basalt-qwen4.service`)

```ini
[Unit]
Description=Basalt v0.11.0 - Qwen4-35B-A3B NVFP4 (OpenAI-compatible API, :8001) - 262K ctx, 5-stream, int8 KV
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/.local/opt/basalt/current
Environment=PATH=%h/.local/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin
ExecStart=%h/.local/opt/basalt/current/bin/basalt serve --config basalt_config.json --api-key-file <PATH_TO_API_KEY_FILE>
Restart=on-failure
RestartSec=15
TimeoutStartSec=900
TimeoutStopSec=60
LimitMEMLOCK=infinity
StandardOutput=journal
StandardError=journal
SyslogIdentifier=basalt-qwen4

[Install]
WantedBy=default.target
```

### SGLang launch configuration (for comparison)

SGLang ran as a systemd-managed Docker container (`--gpus all --network host --ipc host --memory 118111600640 --memory-swap 118111600640 --shm-size 17179869184`) using the `lossless` profile adapted from `sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe`:

- Target checkpoint: `RadixArk/Qwen4-35B-A3B-NVFP4` (46.9 GB, routed experts NVFP4, dense/other layers BF16)
- Drafter checkpoint: `RadixArk/Qwen4-35B-A3B-Dflash2` (0.8 GB)
- Server flags: `--tp-size 1 --context-length 262144 --max-running-requests 5 --mem-fraction-static 0.70 --kv-cache-dtype bf16 --reasoning-parser qwen4 --tool-call-parser qwen4 --cuda-graph-max-bs-decode 5 --chunked-prefill-size 8192 --qsa-indexer-dtype fp8_e4m3 --enable-cache-report --mamba-track-interval 1024 --hybrid-cache-checkpoints-level 3 --enable-linear-replayssm-spec --speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification --no-ple-offload-embedding --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 --sleep-on-idle --enable-strict-thinking`
- Arch env vars: `TORCH_CUDA_ARCH_LIST=12.1a`, `FLASHINFER_CUDA_ARCH_LIST=12.1a`, `CUTE_DSL_ARCH=sm_121a`

## Model file and release SHA256

| Artifact | Size | SHA256 | Verification |
|---|---:|---|---|
| `Qwen4-35B-A3B-NVFP4.basalt` (`jesdga/Qwen4-35B-A3B-Basalt`) | `34,384,266,513` B | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` | Verified locally via `sha256sum` on 2026-12-25; matches Hugging Face listing |
| `basalt-v0.11.0-linux-arm64.tar.gz` (`jesdga95/basalt` `v0.11.0`) | `108,422,552` B | `bb0a8b880d118b54238ae6a092bdcb74f05839545360c92849776731c3321bdb` | Verified locally via `sha256sum`; matches GitHub release digest |
| SGLang container image (`lmsysorg/sglang`, `linux/arm64`) | — | `ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf` | Pinned image digest (`lmsysorg/sglang@sha256:ee7b5f2e...`) |
| `RadixArk/Qwen4-35B-A3B-NVFP4` (11 shards, 46.9 GB) & `RadixArk/Qwen4-35B-A3B-Dflash2` (0.8 GB) | — | *not recorded* | Downloaded via `hf download` on 2026-12-25; per-shard SHA256s were not logged before the SGLang model directory was retired after cutover |

## Exact versions (benchmark date: 2026-12-25)

- **Hardware:** Single NVIDIA DGX Spark (GB10, Grace-Blackwell, `SM 12.1` / `sm_121a`, 20-core ARM64 `aarch64`, 128 GB unified LPDDR5X / ~121 GiB OS-usable RAM)
- **NVIDIA Driver:** `580.173.02` (reported by `basalt doctor` on 2026-12-25; host driver was later upgraded to `580.196.07`)
- **CUDA / cuBLAS / glibc:** CUDA `13.0` (driver-reported), cuBLAS `13.1.1`, glibc `2.39` (`Ubuntu GLIBC 2.39-0ubuntu8.8`)
- **Basalt:** `v0.11.0` (`14a54d7236`, `jesdga95/basalt`, native `linux-arm64` binary, Python `3.13.14` in `uv.lock`-pinned venv; no container)
- **Basalt quantization & KV:** `NVFP4` single-file `.basalt` pack (`jesdga/Qwen4-35B-A3B-Basalt`), `int8` KV cache, `ple-io: "direct"`
- **SGLang:** `0.5.24.dev1+gcd1dc28` (Qwen4 day-0 `linux/arm64` container image, pinned by digest `lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf`; no mutable tag used)
- **SGLang quantization & KV:** `NVFP4` routed experts + `BF16` dense/other layers (`RadixArk/Qwen4-35B-A3B-NVFP4`, `lossless` profile) + `RadixArk/Qwen4-35B-A3B-Dflash2` drafter (block size 8, block verification), `BF16` KV cache, `fp8_e4m3` QSA indexer, `bfloat16` Mamba SSM state

## Test conditions

- **Hardware:** Single DGX Spark (GB10), 128 GB unified memory (~121 GiB usable).
- **Run dates (Asia/Taipei, `+0800`):**
  - SGLang (`bench-qwen4.json`): `2026-12-25T06:37:39+0800`
  - Basalt (`bench-basalt.json`): `2026-12-25T10:53:31+0800`
- **Configured context length:** `262,144` tokens (256K) on both engines.
- **Generation settings:** `max_tokens=512`, `ignore_eos=True`, streaming with `stream_options.include_usage=True`, `temperature=0.7 / top_p=0.8 / top_k=20` (thinking off) and `temperature=0.6 / top_p=0.95 / top_k=20` (thinking on).
- **Concurrency & matrix (18 cases):**
  - Thinking off (`enable_thinking=false`): concurrency `1, 2, 3, 4, 5` × 3 prompts = 15 cases.
  - Thinking on (`enable_thinking=true`): concurrency `1` × 3 prompts = 3 cases.
- **Prompt set (exact strings in [`bench_qwen4.py`](bench_qwen4.py)):** each request prefixes a unique `[kind-conc-idx-ns]` salt to avoid cross-request prefix-cache reuse:
  - `code`: Python LRU cache module with TTL, thread safety, type hints, docstrings, and pytest suite.
  - `prose`: ~600-word English essay on night markets in Taiwan.
  - `zh`: ~800-character Traditional Chinese essay on Taiwan night-market culture.
- **Runs per case:** 1 warm-up call (`code`, thinking off, `c=1`), then **3 measured repetitions** (`reps=3`) per case; table reports the **median** across the 3 repetitions.

## Which to pick (from the numbers)

- **Pick Basalt for throughput, memory headroom, and restart time.** On this GB10, Basalt beat SGLang on **all 18/18 cases** for both per-request decode and aggregate throughput. Rows 1–7 (all code thinking-off cases, and prose at `c=1` and `c=2`) had overlapping SGLang traffic, so treat their ratios as upper estimates:
  - Single-stream (`c=1`, thinking off): **167.8 vs 63.0 tok/s** on code (**2.66×**), **81.1 vs 28.6 tok/s** on prose (**2.83×**), **65.3 vs 32.5 tok/s** on zh (**2.01×**).
  - Single-stream (`c=1`, thinking on): **131.4 vs 64.0 tok/s** on code (**2.05×**), **89.1 vs 39.9 tok/s** on prose (**2.23×**), **91.9 vs 61.1 tok/s** on zh (**1.50×**).
  - 5-stream aggregate (thinking off): **305.8 vs 148.5 tok/s** on code (**2.06×**), **202.5 vs 117.1 tok/s** on prose (**1.73×**), **177.6 vs 100.6 tok/s** on zh (**1.77×**).
  - Basalt also finished the 209K needle probe faster (**46.6 s vs 65.3 s**), used **~24.8 GiB** net memory (vs SGLang's `--mem-fraction-static 0.70` reservation leaving ~15 GiB available), and cold-started in **~23 s** instead of several minutes.
- **Where SGLang had lower TTFT:** SGLang recorded lower median TTFT on **14 of 18 cases**, most consistently on `c=2..4` thinking off (`0.18–0.35 s` vs Basalt's `0.30–0.55 s`) and all three `c=1` thinking-on cases (`0.12–0.13 s` vs Basalt's `0.18–0.19 s`). Basalt had lower TTFT on 4 cases: `code c=1` off (`0.20` vs `0.22 s`), `prose c=1` off (`0.19` vs `0.22 s`), `prose c=2` off (`0.31` vs `0.35 s`), and `code c=5` off (`0.76` vs `2.13 s`, where one SGLang benchmark request was queued behind an unrelated agent session).
- **When SGLang still makes sense:** only if you specifically need the unmodified `RadixArk` NVFP4+BF16 checkpoint with BF16 KV cache, container isolation, or SGLang-specific flags (`--enable-strict-thinking`, radix prefix caching). Measure it on your own prompts first (see caveats).

## Caveats and what was not tested

- **Different checkpoint packs and KV dtypes:** This compares two real deployable GB10 recipes, not identical math. SGLang used `BF16` KV cache and `RadixArk/Qwen4-35B-A3B-NVFP4` (46.9 GB) + separate `DFlash2` drafter (0.8 GB). Basalt used `int8` KV cache and `Qwen4-35B-A3B-NVFP4.basalt` (34.4 GB) with NVMe-backed `ple-io: "direct"`.
- **SGLang DFlash2 underperformed upstream numbers on this host:** Upstream `sojufx` `lossless` benchmarks report `182–185 tok/s` (code) and `79–80 tok/s` (prose) on one GB10. On this host SGLang missed our internal ≥100 tok/s single-stream target, and we have not established why. DFlash2 accept rates in SGLang's journal varied by window: `0.15–0.56` (median `0.35`) during the thinking-off code rows, which includes the agent session; `0.03–0.14` (median `0.07`) during rows 8–15; and `0.04–0.41` (median `0.17`) during the thinking-on rows. Low acceptance is a plausible cause for prose and zh, but not for code.
- **The two engines were not tested under matched load:** an unrelated agent session with 60K–80K-token prompts overlapped rows 1–7 on SGLang. The `2.13 s` TTFT in row 5 includes a benchmark request queued behind that session, which held one of the five slots. Basalt's journal shows only benchmark requests during its run. In the other direction, Basalt ran beside a 39 GiB synthetic memory load that SGLang did not have (next bullet).
- **The near-idle SGLang check proves nothing about background load:** an earlier version of this page cited `22.0 tok/s` (code) and `22.3 tok/s` (prose) from a near-idle probe as confirmation that background load was not the problem. That was wrong. The probe used different prompts, ran once per prompt, and counted stream chunks rather than tokens. SGLang's own journal logged accept rates of `0.32–0.65` and `68–119 tok/s` around the same probe. A clean SGLang re-run has not been done.
- **Thinking-on rows (16–18) had different limits:** Basalt's journal shows it capping thinking at 240 tokens in these runs. SGLang's journal shows no such cap. The effect on speed is unknown.
- **Basalt memory pressure test and swap:** `bench-basalt.json` was recorded while a 39 GiB synthetic ballast process topped up a real ComfyUI workload (~20.4 GiB) to simulate a ~60 GiB co-resident load. Under that synthetic load, host `MemAvailable` started at `48.4 GiB` before Basalt launch, dropped to `23.5 GiB` idle (`16.78 GiB` minimum during the bench — missing a ≥30 GiB idle-headroom target that is arithmetic-impossible with ~60 GiB + ~15 GiB other services + ~25 GiB engine on 121 GiB), and swap rose from `0.95 GiB` (pre-Basalt) to `2.85–3.38 GiB` (flat during decode, no thrashing). Re-running without the synthetic ballast (real ComfyUI ~20 GiB only, 1 repetition) kept swap at `0.00 GiB`, host `MemAvailable` at `54–55 GiB`, and reproduced the speeds (`c=1` thinking off: code `172.7`, prose `80.6`, zh `66.9 tok/s`; `c=5` agg: `301.8` / `201.6` / `174.5 tok/s`).
- **Engine failures:** Neither engine failed any of the 18 benchmark cases (`ok: true` across all 18/18 rows in both JSONs), any of the 5 canary checks, or the 209K needle probe.
- **Not measured / not tested:**
  - Standalone prefill throughput (`prefill tok/s`) across varying prompt lengths — only short-prompt TTFT in the 18-case matrix plus total wall time on one 209K needle probe.
  - Concurrency above 5 (`max-running` / `--max-running-requests` was capped at 5 on both engines) or `thinking=true` at concurrency > 1 (only `c=1` was tested with thinking enabled).
  - Head-to-head automated accuracy / perplexity evaluation on this host. Only the 5-case functional canary and 209K needle probe were run locally; the Basalt Hugging Face card reports KLD `0.071` and top-1 `93.7%` vs BF16, which was not independently re-run here.
  - Multi-turn conversation-cache / radix-cache hit rates under long agent sessions.
  - Lossy SGLang MXFP8 profiles (`fast` / `fastest` / `lean`), which were intentionally not tested.

## Reproducing the table

From the repository root:

```bash
python3 -I qwen4-35b-a3b/make_table.py
```

Setup guide: [Deploy Qwen4-35B-A3B on a DGX Spark](https://slashmantools.us/blog/deploy-qwen-35b-dgx-spark-tutorial-bppdqp/) · Back to [DGX Spark (GB10) field notes](../README.md) · Related: [Note 10 — Qwen3-4B on GB10: vLLM vs llama.cpp vs Ollama](../README.md#10-qwen3-4b-on-gb10-vllm-vs-llamacpp-vs-ollama)
