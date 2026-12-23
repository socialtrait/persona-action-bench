#!/usr/bin/env python3
"""Append-only JSONL cache so a cancelled run keeps every finished call.

Before this, dilemmas.py and counterfactual.py wrote their output only when the whole run
finished: stopping a 1,000-post extraction after an hour saved nothing. Each stage now writes
every finished unit to benchmark_results/cache/<name>.jsonl the moment it completes, and a
re-run of the same command skips whatever is already there.

The key is a hash of EVERYTHING that determines the result (model, the exact prompt text, the
item). Change a prompt and the key changes, so a stale result is never reused by accident.
"""
import hashlib, json, os, threading

DIR = "benchmark_results/cache"


def key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()[:24]


class JsonlCache:
    def __init__(self, name):
        os.makedirs(DIR, exist_ok=True)
        self.path = f"{DIR}/{name}.jsonl"
        self.lock = threading.Lock()
        self.data = {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self.data[r["k"]] = r["v"]
                    except Exception:          # a line cut off by a kill mid-write
                        continue

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        with self.lock:
            self.data[k] = v
            with open(self.path, "a") as f:
                f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
                f.flush()
        return v
