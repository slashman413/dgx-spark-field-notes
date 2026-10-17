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

---

## 1. `nvidia-smi` shows no memory usage

**Symptom:** `nvidia-smi` shows GPU utilization but no meaningful memory numbers, so you can't
tell how much room is left for another model.

**Cause:** GB10 has no separate VRAM. CPU and GPU share a single LPDDR5X pool, and `nvidia-smi`
cannot report usage for it.

**Fix:** use the OS view of the pool:

```bash
free -h                      # "available" is your real headroom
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

**Cause:** this is memory contention, not an OOM. The vLLM container has a docker **restart policy**.
`docker stop` frees the memory, docker restarts the container a few seconds later, and vLLM grabs
the pool back while SGLang is still loading weights.

**Fix:** turn off the restart policy before you stop the container, and turn it back on after:

```bash
docker update --restart=no <vllm-container>
docker stop <vllm-container> <other-heavy-containers>
# ... boot the other engine ...
docker update --restart=unless-stopped <vllm-container>   # when you swap back
```

Systemd units with `Restart=always` cause the same problem. Stop the *unit*, not just the process.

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
[llm-calc](https://slashmantools.us/llm-calc/) (has a DGX Spark preset). Give every container
a hard limit (e.g. `--memory 110g`) so it fails cleanly instead of taking a neighbour down with it.

## 7. `EngineCore` fatal error / illegal memory access under concurrency

**Symptom** (vLLM v0.25, GB10):

```
EngineCore encountered a fatal error
torch.AcceleratorError: CUDA error: an illegal memory access was encountered
```

The scheduler dump shows ≥2 running requests and `scheduled_spec_decode_tokens`.

**Cause:** MTP speculative decoding + concurrent requests hits a kernel bug. Long single-stream
outputs crash too (see vLLM #40756).

**Fix:** remove `--speculative-config` and use batching instead. At `--max-num-seqs 4` we measured
**45.7 tok/s aggregate** against 14 tok/s for single-stream MTP, without the crashes.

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

---

## Want the whole setup instead of the fixes?

The **[DGX Spark dual-model deployment kit](https://slashmaster6.gumroad.com/l/bppdqp?utm_source=github&utm_medium=field-notes)** contains
the files behind these notes: systemd units with serialized model loading, a watchdog config that
won't reboot-loop, unified-memory budgeting formulas, and the full incident playbook in English
and 繁體中文.

Hit something that isn't listed here? [Open an issue](../../issues) with the error text, and I'll
add it if I can reproduce it.

---

Notes are licensed [CC BY 4.0](LICENSE): share and adapt them with attribution.
Built by [@slashman413](https://github.com/slashman413) · [slashmantools.us](https://slashmantools.us/)
