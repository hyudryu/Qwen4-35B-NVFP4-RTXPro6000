#!/usr/bin/env python3
"""Prose / Coding / Counting decode matrix across concurrency levels.

Reports steady-window aggregate tok/s, per-user tok/s, median TTFT, ms/step, tok/step, and
MTP acceptance rate (from Prometheus /metrics deltas). Adapted from
ERNIE-5.5-Flash-Preview-2-RTXPro6000/bench/step_matrix.py.
"""
import argparse, hashlib, http.client, json, pathlib, re, statistics, time
from concurrent.futures import ThreadPoolExecutor

TOPICS = [
    "a lighthouse keeper", "a retired cartographer", "a night-shift baker", "a beekeeper",
    "a ferry pilot", "a violin repairer", "a glacier researcher", "a train conductor",
]
CODE = [
    "an LRU cache class", "a trie with insert/search/prefix methods", "a min-heap from scratch",
    "Dijkstra's shortest path", "a JSON tokenizer", "a token-bucket rate limiter",
    "a union-find with path compression", "a CSV parser handling quoted fields",
]
WL = {
    "prose": lambda i: f"Write a vivid, detailed short story (about 700 words) about {TOPICS[i % 8]}.",
    "coding": lambda i: f"Implement {CODE[i % 8]} in Python with type hints, docstrings, and unit tests.",
    "counting": lambda i: f"Count from 1 to {400 + i} in words, one number per line (e.g. 'one', 'two', ...). Output only the list.",
}


def get_metrics(host, port):
    c = http.client.HTTPConnection(host, port, timeout=30)
    c.request("GET", "/metrics")
    t = c.getresponse().read().decode()
    d = {}
    for k in ("num_drafts_total", "num_accepted_tokens_total", "num_draft_tokens_total"):
        m = re.search(rf"^vllm:spec_decode_{k}\{{[^}}]*\}} ([0-9.e+]+)", t, re.M)
        d[k] = float(m.group(1)) if m else 0.0
    d["requests"] = sum(float(m) for m in re.findall(r"^vllm:request_success_total\{[^}]*\} ([0-9.e+]+)$", t, re.M))
    d["generation_tokens"] = sum(float(m) for m in re.findall(r"^vllm:generation_tokens_total\{[^}]*\} ([0-9.e+]+)$", t, re.M))
    return d


def stream_one(host, port, model, prompt, max_tokens, salt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "cache_salt": salt,
    }
    t0 = time.perf_counter()
    c = http.client.HTTPConnection(host, port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:400]!r}")
    usage_times = []
    chunk_times = []
    ttft = None
    ctok = 0
    cached = None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        ev = json.loads(payload)
        now = time.perf_counter()
        got_text = any(
            (ch.get("delta") or {}).get(k)
            for ch in (ev.get("choices") or [])
            for k in ("content", "reasoning_content", "reasoning")
        )
        if got_text:
            if ttft is None:
                ttft = now - t0
            chunk_times.append(now)
        u = ev.get("usage")
        if u:
            details = u.get("prompt_tokens_details") or {}
            if "cached_tokens" in details:
                cached = details["cached_tokens"]
            new_ctok = u.get("completion_tokens", 0)
            if new_ctok != ctok:
                ctok = new_ctok
                usage_times.append((now, ctok))
                if ttft is None:
                    ttft = now - t0
    e2e = time.perf_counter() - t0
    c.close()
    assert cached in (0, None), f"Expected cold prefix, got cached_tokens={cached}"
    if len(usage_times) >= 3:
        times = usage_times
    else:
        # Fallback if server only sends final usage chunk: map chunk arrivals linearly to final ctok
        n = max(len(chunk_times), 1)
        times = [(t, ctok * (idx + 1) / n) for idx, t in enumerate(chunk_times)]
    return {"times": times, "ttft_s": ttft, "e2e_s": e2e, "completion_tokens": ctok, "continuous_usage": len(usage_times) >= 3}


def interp(times, t):
    prev = None
    for x in times:
        if x[0] > t:
            break
        prev = x
    return prev[1] if prev else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--levels", default="1,2,4,8,16,32")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    levels = [int(x) for x in a.levels.split(",")]
    run_salt = hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:16]

    # Warmup
    stream_one(a.host, a.port, a.model, WL["prose"](0), 64, f"{run_salt}-warm")

    rows = []
    for w, fn in WL.items():
        for c in levels:
            m0 = get_metrics(a.host, a.port)
            t_start = time.perf_counter()
            with ThreadPoolExecutor(c) as ex:
                res = list(ex.map(
                    lambda i: stream_one(a.host, a.port, a.model, fn(i), a.max_tokens, f"{run_salt}-{w}-c{c}-{i}"),
                    range(c),
                ))
            wall = time.perf_counter() - t_start
            m1 = get_metrics(a.host, a.port)
            req_delta = m1["requests"] - m0["requests"]
            assert req_delta == c, f"Competing traffic detected: expected {c}, got {req_delta}"
            a_t = max(r["times"][0][0] for r in res)
            b_t = min(r["times"][-1][0] for r in res)
            if b_t > a_t:
                agg = sum(interp(r["times"], b_t) - interp(r["times"], a_t) for r in res) / (b_t - a_t)
            else:
                agg = sum(r["completion_tokens"] for r in res) / wall
            e2e_agg = sum(r["completion_tokens"] for r in res) / wall
            dr = m1["num_drafts_total"] - m0["num_drafts_total"]
            acc = m1["num_accepted_tokens_total"] - m0["num_accepted_tokens_total"]
            dt = m1["num_draft_tokens_total"] - m0["num_draft_tokens_total"]
            tps = 1.0 + acc / dr if dr else 1.0
            per = agg / c
            step_ms = (tps / per) * 1e3 if per else 0.0
            acc_pct = (acc / dt * 100.0) if dt else 0.0
            ttft_med = statistics.median(r["ttft_s"] for r in res)
            avg_toks = statistics.mean(r["completion_tokens"] for r in res)
            row = {
                "workload": w,
                "concurrency": c,
                "steady_aggregate_tps": agg,
                "e2e_aggregate_tps": e2e_agg,
                "per_user_tps": per,
                "ms_per_step": step_ms,
                "tok_per_step": tps,
                "accept_pct": acc_pct,
                "ttft_p50_s": ttft_med,
                "avg_completion_tokens": avg_toks,
                "continuous_usage": all(r["continuous_usage"] for r in res),
            }
            rows.append(row)
            print(
                f"{w + '-C' + str(c):13s} agg {agg:7.1f} tok/s (e2e {e2e_agg:7.1f}) | per-user {per:6.1f} | "
                f"{step_ms:5.1f} ms/step | {tps:.2f} tok/step | accept {acc_pct:4.1f}% | ttft {ttft_med*1e3:5.1f} ms",
                flush=True,
            )
    means = []
    for c in levels:
        sub = [r for r in rows if r["concurrency"] == c]
        m = {
            "concurrency": c,
            "mean_aggregate_tps": statistics.mean(r["steady_aggregate_tps"] for r in sub),
            "mean_per_user_tps": statistics.mean(r["per_user_tps"] for r in sub),
            "mean_ms_per_step": statistics.mean(r["ms_per_step"] for r in sub),
            "mean_tok_per_step": statistics.mean(r["tok_per_step"] for r in sub),
            "mean_accept_pct": statistics.mean(r["accept_pct"] for r in sub),
        }
        means.append(m)
        print(
            f"mean C{c:<2d}: agg {m['mean_aggregate_tps']:7.1f} | per-user {m['mean_per_user_tps']:6.1f} | "
            f"{m['mean_ms_per_step']:5.2f} ms/step | {m['mean_tok_per_step']:.2f} tok/step | accept {m['mean_accept_pct']:4.1f}%",
            flush=True,
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"model": a.model, "max_tokens": a.max_tokens, "levels": levels, "rows": rows, "means": means}, indent=2))


if __name__ == "__main__":
    main()
