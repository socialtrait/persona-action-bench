#!/usr/bin/env python3
"""Fork-targeted anchoring: find the story beats where a character's path could BRANCH.

The even-sampled anchoring in book_utils.build_windows spaces windows uniformly over the
arc, so it lands on whatever decision-shaped moment happens to be nearby — a mix of genuine
high-stakes forks and trivial moments. This module instead locates the character's actual
BRANCH POINTS (the fork the whole scene turns on) via a cheap map-reduce scan:

  map    : slide a window over the book; per chunk, a cheap structured call lists up to N
           high-stakes decisions for the character, each with a verbatim quote + stakes 1-5.
  locate : the verbatim quote is grounded host-side (verify_quote) to a global offset.
  reduce : drop below-threshold / ungroundable candidates, dedupe by proximity, keep the
           top-K by stakes, return them in reading order.

Returned offsets drop straight into build_windows-style windowing, so fold/extract are
unchanged — only WHERE we look changes.
"""
import json, re
from concurrent.futures import ThreadPoolExecutor
from persona_bench.book_utils import verify_quote, tier_of

def _chunk_prompt(character, aliases, chunk):
    return (
        f"In the PASSAGE below, find moments where **{character}** (aliases {aliases}) faces a "
        f"HIGH-STAKES DECISION — a genuine branching point where their path could go two ways "
        f"and the choice reveals or tests who they are (accept/refuse a proposal, leave/stay, "
        f"confront/submit, a moral or life choice). IGNORE trivial actions (glancing, walking, "
        f"small talk, reading over a shoulder).\n"
        f"Only take decisions made in the story's PRESENT, in the order the story tells them. SKIP "
        f"flashbacks, remembered or recounted past events, and time jumps (a scene set earlier "
        f"than the surrounding narrative): the person there is not yet who the story has shown "
        f"so far.\n"
        f"For each, give: a `quote` copied VERBATIM from the passage at/just before the decision "
        f"(a substantial clause), a one-line `desc`, and `stakes` 1-5 (5 = life-altering fork).\n"
        f"Return ONLY JSON {{\"moments\": [{{\"quote\": str, \"desc\": str, \"stakes\": int}}]}} — "
        f"empty list if {character} faces no real decision here.\n\nPASSAGE:\n\"\"\"\n{chunk}\n\"\"\""
    )

def find_forks(client, model, book, character, aliases, k=8, chunk=50000, overlap=3000,
               min_stakes=3, min_gap=4000, select="spread", llm_json=None, usage=None):
    """Return up to k fork anchors [{offset, desc, stakes, quote}] in reading order.

    select="topk"   : the k highest-stakes forks (clusters on the dramatic peak).
    select="spread" : split the arc into k equal bins, take the highest-stakes fork in each
                      (guarantees early/mid/late coverage — a formation trajectory, not just
                      the climax); empty bins are back-filled with the next-highest leftovers.

    `llm_json` is injected (from trajectory.py) to reuse its parse+usage-tracking call.
    """
    step = chunk - overlap
    segs = [(b, book[b:b + chunk]) for b in range(0, max(1, len(book)), step)]
    segs = [(b, seg) for b, seg in segs if len(seg) >= 500]

    def scan(bs):                                  # chunks are independent: scan them in parallel
        base, seg = bs
        u = {key: 0 for key in usage} if usage is not None else None
        out = llm_json(client, model, _chunk_prompt(character, aliases, seg), usage=u)
        found = []
        for m in (out or {}).get("moments", []):
            q = m.get("quote", "")
            try:
                stakes = int(m.get("stakes", 0))
            except (TypeError, ValueError):
                stakes = 0
            if stakes < min_stakes or not q:
                continue
            v = verify_quote(seg, q)                   # locate within the chunk, then globalize
            if not v or tier_of(v) not in ("FULL", "PARTIAL"):
                continue
            found.append({"offset": base + v["start"], "desc": m.get("desc", ""),
                          "stakes": stakes, "quote": v["text"]})
        return found, u

    cands = []
    with ThreadPoolExecutor(max_workers=max(1, len(segs))) as ex:   # API_SLOTS caps the real calls
        for found, u in ex.map(scan, segs):
            cands += found
            if usage is not None:                      # merge per-chunk usage single-threaded
                for key in usage:
                    usage[key] += u[key]
    return select_forks(cands, len(book), k, min_gap=min_gap, select=select)


def select_forks(cands, book_len, k, min_gap=4000, select="spread"):
    """Reduce grounded fork candidates [{offset, desc, stakes, quote}] to k anchors in reading
    order. Shared by the flat chunk scan and the RLM engine so both select identically."""
    # dedupe by proximity — keep the higher-stakes of two near-duplicate anchors
    cands.sort(key=lambda c: (c["offset"]))
    deduped = []
    for c in cands:
        if deduped and c["offset"] - deduped[-1]["offset"] < min_gap:
            if c["stakes"] > deduped[-1]["stakes"]:
                deduped[-1] = c
            continue
        deduped.append(c)
    if select == "topk":
        top = sorted(deduped, key=lambda c: -c["stakes"])[:k]
        return sorted(top, key=lambda c: c["offset"])
    # spread: highest-stakes fork per arc-bin, back-fill empty bins with leftovers
    L = max(1, book_len)
    bins = {}
    for c in deduped:
        b = min(k - 1, int(c["offset"] / L * k))
        if b not in bins or c["stakes"] > bins[b]["stakes"]:
            bins[b] = c
    chosen = list(bins.values())
    if len(chosen) < k:
        picked = {id(c) for c in chosen}
        leftover = sorted((c for c in deduped if id(c) not in picked),
                          key=lambda c: -c["stakes"])
        chosen += leftover[:k - len(chosen)]
    return sorted(chosen, key=lambda c: c["offset"])
