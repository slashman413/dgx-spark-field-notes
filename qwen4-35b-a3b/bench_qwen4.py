#!/usr/bin/env python3
"""Decode-speed benchmark for the local SGLang endpoint (task d289c194). Stdlib only.

Measures per-request decode tok/s = completion_tokens / (t_last_token - t_first_token) over a
streamed chat completion, and aggregate tok/s across N concurrent requests. Prompts: code and
prose, thinking off (decode speed) and thinking on (realistic agent use).

Usage: BASE_URL=http://127.0.0.1:8001/v1 MODEL=qwen4-35b-a3b API_KEY=... python3 -I bench_qwen4.py [out.json]
"""
import json, os, sys, threading, time, urllib.request, statistics

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b")
KEY = os.environ.get("API_KEY", "")
MAXTOK = int(os.environ.get("MAX_TOKENS", "512"))
CONC = [int(x) for x in os.environ.get("CONC", "1,2,3,4,5").split(",")]
REPS = int(os.environ.get("REPS", "3"))

PROMPTS = {
    "code": "Write a complete Python module implementing an LRU cache class with get/put, a TTL option, "
            "thread safety, type hints, docstrings, and a pytest test suite covering edge cases.",
    "prose": "Write a detailed, original essay (about 600 words) on how night markets in Taiwan shape "
             "neighbourhood life, covering food, economics, and social ties. Use flowing paragraphs.",
    "zh": "請用繁體中文寫一篇約800字的文章，介紹台灣夜市文化對社區生活、飲食與經濟的影響，分段落敘述。",
}


def one(prompt, thinking, out, salt):
    body = {
        "model": MODEL, "stream": True, "max_tokens": MAXTOK,
        "messages": [{"role": "user", "content": f"[{salt}] {prompt}"}],
        "chat_template_kwargs": {"enable_thinking": thinking},
        "stream_options": {"include_usage": True},
        "temperature": 0.6 if thinking else 0.7, "top_p": 0.95 if thinking else 0.8, "top_k": 20,
        "ignore_eos": True,
    }
    hdr = {"Content-Type": "application/json"}
    if KEY:
        hdr["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(), headers=hdr)
    t0 = time.time(); tfirst = None; tlast = None; ntok = None; chunks = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                ntok = ev["usage"].get("completion_tokens")
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.time()
                    tfirst = tfirst or now
                    tlast = now
                    chunks += 1
    ntok = ntok or chunks
    dec = (ntok - 1) / (tlast - tfirst) if tfirst and tlast and tlast > tfirst else 0.0
    out.append({"tokens": ntok, "ttft": (tfirst or t0) - t0, "decode_tps": dec, "wall": time.time() - t0})


def run(kind, thinking, n):
    res = []
    ths = [threading.Thread(target=one, args=(PROMPTS[kind], thinking, res, f"{kind}-{n}-{i}-{time.time_ns()}"))
           for i in range(n)]
    t0 = time.time()
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.time() - t0
    return {"per_req_tps": statistics.mean(r["decode_tps"] for r in res),
            "agg_tps": sum(r["tokens"] for r in res) / wall,
            "ttft": statistics.mean(r["ttft"] for r in res), "n_ok": len(res)}


def main():
    results = []
    run("code", False, 1)  # warm-up
    for thinking in (False, True):
        for kind in PROMPTS:
            for n in (CONC if not thinking else [1]):
                reps = [run(kind, thinking, n) for _ in range(REPS)]
                row = {"kind": kind, "thinking": thinking, "conc": n,
                       "per_req_tps_median": statistics.median(r["per_req_tps"] for r in reps),
                       "agg_tps_median": statistics.median(r["agg_tps"] for r in reps),
                       "ttft_median": statistics.median(r["ttft"] for r in reps),
                       "ok": all(r["n_ok"] == n for r in reps), "reps": REPS}
                results.append(row)
                print(f"{kind:5s} think={int(thinking)} c={n}  per-req {row['per_req_tps_median']:6.1f} tok/s  "
                      f"agg {row['agg_tps_median']:6.1f} tok/s  ttft {row['ttft_median']:.2f}s  ok={row['ok']}", flush=True)
    if len(sys.argv) > 1:
        json.dump({"model": MODEL, "base": BASE, "max_tokens": MAXTOK, "results": results,
                   "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
