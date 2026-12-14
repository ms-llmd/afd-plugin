"""Readiness gates 2-7 and coherence prompts for the native GLM-5.3 P/D deployment
(Task 1 section 6). Stdlib HTTP only; the tokenizer builds the 128K-token prompts.

Usage: python3 gates.py OUT_DIR [gate ...]   (default: all)
"""
import json
import random
import re
import sys
import time
import urllib.request

PROXY = "http://glm-proxy:18305"
PREFILL = "http://glm-prefill-0-0.glm-prefill-0:18301"
import os
DECODE = os.environ.get("GATE_DECODE", "http://glm-decode-0-0.glm-decode-0:18303")
MODEL = "glm-5.3"
TOKENIZER = ("/mnt/lustre/user-afd/hf/hub/models--zai-org--GLM-5.3/snapshots/"
             "ba32f8c19c8738e2c57c71798c601d477a7bf844")
DP = 8
OUT = sys.argv[1]
lines = []


def log(msg):
    print(msg, flush=True)
    lines.append(msg)


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ttft(url, body, timeout=1800):
    """Seconds to the first streamed content chunk."""
    body = dict(body, stream=True)
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:") and "[DONE]" not in line and first is None:
                d = json.loads(line[5:])
                ch = d.get("choices") or [{}]
                if ch[0].get("delta", {}).get("content") or ch[0].get("text"):
                    first = time.time() - t0
    return first


def metric(base, name, label=None):
    """Sum of a Prometheus metric over all series (optionally those containing label)."""
    total = 0.0
    for ln in get(base + "/metrics").splitlines():
        if ln.startswith(name) and (ln[len(name)] in "{ ") and (label is None or label in ln):
            total += float(ln.rsplit(" ", 1)[1])
    return total


def chat(q, max_tokens=64, seed=0):
    return post(PROXY + "/v1/chat/completions", {
        "model": MODEL, "messages": [{"role": "user", "content": q}],
        "max_tokens": max_tokens, "temperature": 0, "seed": seed})


def gate2():
    for name, base in (("prefill", PREFILL), ("decode", DECODE)):
        ids = [m["id"] for m in json.loads(get(base + "/v1/models"))["data"]]
        log(f"gate2 {name} /v1/models -> {ids} {'PASS' if MODEL in ids else 'FAIL'}")


def gate3():
    ids = [m["id"] for m in json.loads(get(PROXY + "/v1/models"))["data"]]
    log(f"gate3 proxy /v1/models -> {ids} {'PASS' if MODEL in ids else 'FAIL'}")


def gate4():
    p0, d0 = metric(PREFILL, "vllm:request_success_total"), metric(DECODE, "vllm:request_success_total")
    r = chat("The capital of France is", 64)
    text = r["choices"][0]["message"]["content"] or ""
    p1, d1 = metric(PREFILL, "vllm:request_success_total"), metric(DECODE, "vllm:request_success_total")
    ok = "Paris" in text and p1 > p0 and d1 > d0
    log(f"gate4 answer={text[:120]!r} prefill success {p0:.0f}->{p1:.0f} decode {d0:.0f}->{d1:.0f} "
        f"{'PASS' if ok else 'FAIL'}")


def gate5():
    lbl = 'source="external_kv_transfer"'
    k0 = metric(DECODE, "vllm:prompt_tokens_by_source_total", lbl)
    import concurrent.futures as cf
    qs = [f"Give one word that rhymes with the number {i}." for i in range(4 * DP)]
    with cf.ThreadPoolExecutor(4 * DP) as ex:
        res = list(ex.map(lambda q: chat(q, 16), qs))
    ok_n = sum(1 for r in res if r["choices"][0]["message"]["content"])
    k1 = metric(DECODE, "vllm:prompt_tokens_by_source_total", lbl)
    ok = ok_n == len(qs) and k1 > k0
    log(f"gate5 {ok_n}/{len(qs)} ok, decode external_kv_transfer tokens {k0:.0f}->{k1:.0f} "
        f"{'PASS' if ok else 'FAIL'}")


def long_prompt(tok, n_tokens, seed):
    rnd = random.Random(seed)
    words = re.findall(r"[a-z]{3,10}", " ".join(tok.convert_ids_to_tokens(range(5000, 40000))).lower())
    words = sorted(set(words)) or ["alpha", "beta"]
    text = " ".join(rnd.choice(words) for _ in range(n_tokens))
    ids = tok(text)["input_ids"][:n_tokens]
    return tok.decode(ids)


def gate6():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
    n = 128 * 1024
    a, b = long_prompt(tok, n, 1), long_prompt(tok, n, 2)
    body = {"model": MODEL, "max_tokens": 1, "temperature": 0}
    t0 = time.time()
    post(PREFILL + "/v1/completions", dict(body, prompt=a))
    prefill_only = time.time() - t0
    proxy_ttft = ttft(PROXY + "/v1/completions", dict(body, prompt=b, max_tokens=8))
    diff = proxy_ttft - prefill_only
    log(f"gate6 {n}-token prompt: prefill-only {prefill_only:.2f}s, proxy TTFT {proxy_ttft:.2f}s, "
        f"difference {diff:.2f}s {'PASS' if diff < 2.0 else 'FAIL'}")


def gate7():
    time.sleep(30)
    v = get(DECODE + "/metrics")
    vals = [float(ln.rsplit(" ", 1)[1]) for ln in v.splitlines() if ln.startswith("vllm:kv_cache_usage_perc")]
    mx = max(vals) if vals else -1
    log(f"gate7 decode kv_cache_usage_perc max over engines after 30 s idle = {mx:.4f} "
        f"{'PASS' if 0 <= mx < 0.01 else 'FAIL'}")


def coherence():
    qs = ["What is the capital of France? Answer in one sentence.",
          "A train travels 180 km in 2 hours and then 120 km in 1.5 hours. What is its average speed "
          "for the whole trip in km/h? Show the calculation briefly.",
          "Write a Python function that returns the n-th Fibonacci number iteratively. Only the code."]
    with open(f"{OUT}/coherence.jsonl", "w") as f:
        for q in qs:
            a = chat(q, 256)["choices"][0]["message"]["content"]
            f.write(json.dumps({"prompt": q, "answer": a}) + "\n")
            log(f"coherence {q[:40]!r} -> {a[:160]!r}")


GATES = {"2": gate2, "3": gate3, "4": gate4, "5": gate5, "6": gate6, "7": gate7, "c": coherence}
for g in (sys.argv[2:] or list(GATES)):
    try:
        GATES[g]()
    except Exception as e:  # record and continue
        log(f"gate{g} ERROR {type(e).__name__}: {e}")
with open(f"{OUT}/gates.txt", "a") as f:
    f.write("\n".join(lines) + "\n")
