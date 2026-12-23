"""RLM engine for the flat trajectory pipeline (persona_bench/trajectory.py).

Same algorithm, same prompts, same schemas, same host-side checks as the flat pipeline. The
RLM replaces only the two steps whose input is LONG TEXT, because those are the steps where the
flat pipeline has to cut the text down to fit one call:

  fork finding  flat: one call per 50k-char chunk, each blind to the rest of the book.
                rlm : one RLM run over the whole book in its REPL (context['book']).
  fold          flat: the gap since the previous fork, truncated to its last FOLD_CAP=4000 chars.
                rlm : one RLM run per fork over the FULL gap (context['new_text']).

Everything else (cast discovery, the two-call decision extraction, the scene cut, provenance
grading, item building) stays a direct call and is imported unchanged from trajectory.py.

The task text given to the RLM is built by the flat pipeline's own prompt functions; only the
inline text slot is replaced by a pointer to the REPL variable that holds it. Outputs are
validated against Pydantic schemas mirroring the flat pipeline's JSON shapes, and every quote
is then verified host-side exactly as in the flat pipeline. Causality is enforced by what the
RLM is given: the fold run only ever receives book[prev_p : scene_cut(p)].
"""
import os, re
from typing import Optional

from pydantic import BaseModel, Field

import fast_rlm
from fast_rlm import RLMConfig
from persona_bench import trajectory as T
from persona_bench.book_utils import verify_quote, tier_of
from persona_bench.forks import _chunk_prompt, select_forks
from persona_bench.rlm_tools import (doc_outline, doc_search, doc_sentences, doc_window,
                                     doc_count, doc_mentions, _rlm_register)

os.environ.setdefault("RLM_MODEL_API_KEY", os.environ.get("API_KEY", ""))
os.environ.setdefault("RLM_MODEL_BASE_URL", os.environ.get("API_BASE", "https://openrouter.ai/api/v1"))

# _rlm_register must ship with the search tools: doc_search / doc_sentences / doc_mentions call it.
TOOLS = [_rlm_register, doc_outline, doc_search, doc_sentences, doc_window, doc_count, doc_mentions]


def unwrap(text):
    """Join Gutenberg's hard line wraps (keep paragraph breaks) so quotes the agent copies are plain
    substrings. Host verification is whitespace-insensitive, so offsets in the original book still
    resolve."""
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


# ---------- schemas (mirror the flat pipeline's JSON) ----------
class Moment(BaseModel):
    quote: str = Field(description="copied VERBATIM from the book at/just before the decision")
    desc: str
    stakes: int = Field(description="1-5, 5 = life-altering fork")

class Moments(BaseModel):
    moments: list[Moment]

class Trait(BaseModel):
    trait: str
    status: str = Field(description="'emerging' or 'established'")
    evidence: str = Field(description="SHORT verbatim quote from the text shown")

class Relationship(BaseModel):
    who: str
    stance_now: str
    evidence: str = Field(description="SHORT verbatim quote from the text shown")

class Profile(BaseModel):
    backstory_so_far: str
    traits_so_far: list[Trait]
    relationships_so_far: list[Relationship]
    mood_now: str


SUB_MODEL = "google/gemini-4-neon"   # reads the pieces handed out by llm_query / batch_llm_query


def make_cfg(model, sub_model=SUB_MODEL, budget=2.0, max_calls=60, depth=1, truncate=30000):
    cfg = RLMConfig.default()
    cfg.primary_agent = model             # root: plans the reading and writes the final answer
    cfg.sub_agent = sub_model or model
    cfg.max_money_spent = budget          # OpenRouter may report cost 0, so max_calls is the real guard
    cfg.max_global_calls = max_calls
    cfg.max_completion_tokens = 600_000  # run-wide; neon sub-agents spend ~30k+ on reasoning each
    cfg.max_depth = depth
    cfg.truncate_len = truncate           # must fit one batch: a sub-agent reads its batch by printing it
    return cfg


LLM_KWARGS = None   # e.g. {"reasoning": {"effort": "low"}}; applies to root AND sub-agents


def _run(task, context, schema, cfg, log, instruction=None):
    r = fast_rlm.run({"task": task, "context": context}, config=cfg, output_schema=schema,
                     tools=TOOLS, verbosity="silent", instruction=instruction,
                     llm_kwargs=LLM_KWARGS)
    res = r.get("results") if isinstance(r, dict) else None
    if log is not None:
        log.append({"usage": r.get("usage") if isinstance(r, dict) else None,
                    "log_file": r.get("log_file") if isinstance(r, dict) else None})
    return res if isinstance(res, dict) else None


READ_NOTE = ("\n\nHOW TO READ: the text is NOT pasted here; it is the Python variable {var} "
             "({n:,} chars). Every part of it must be read; do not skip parts.\n"
             "- Never print the whole text, and never write the answer before the text has been "
             "read: the answer must be built from what the reading returned, not from memory.\n"
             "- A good approach: cut the text in order into pieces of about 20-30k chars (at "
             "chapter breaks where possible) and use batch_llm_query so that each piece returns, "
             "via a schema, the evidence this task needs from it, with quotes copied VERBATIM. "
             "Then combine that evidence, in reading order, into the final answer yourself.\n"
             "- Keep code cells short. Copy every quote VERBATIM from the text.")


# ---------- fork finding over the whole book ----------
def rlm_find_forks(book, character, aliases, k, cfg, log=None, **select_kw):
    slot = "<<the whole book: see HOW TO READ below>>"
    task = (_chunk_prompt(character, aliases, slot).replace("PASSAGE", "BOOK")
            + READ_NOTE.format(var="context['book']", n=len(book)))
    res = _run(task, {"book": book}, Moments, cfg, log)
    cands = []
    for m in (res or {}).get("moments", []):
        q, stakes = m.get("quote", ""), int(m.get("stakes") or 0)
        if stakes < select_kw.get("min_stakes", 3) or not q:
            continue
        v = verify_quote(book, q)                          # same host check as the flat scan
        if v and tier_of(v) in ("FULL", "PARTIAL"):
            cands.append({"offset": v["start"], "desc": m.get("desc", ""), "stakes": stakes,
                          "quote": v["text"]})
    raw = len((res or {}).get("moments", []))
    return select_forks(cands, len(book), k, **{k_: v for k_, v in select_kw.items()
                                               if k_ != "min_stakes"}), {"proposed": raw,
                                                                         "grounded": len(cands)}


# ---------- fold over the full gap ----------
def gather_batches(text, names, window=700, max_chars=28000):
    """Collect every passage around a mention of the person (any alias), merge overlapping ones,
    and pack them IN READING ORDER into batches of at most max_chars. Returns
    {"n_passages", "chars_kept", "chars_total", "batches": [str, ...]}. Never print the batches;
    hand them to sub-agents."""
    import re
    alts = sorted((re.escape(n) for n in names if n), key=len, reverse=True)
    rx = re.compile(r"\b(?:" + "|".join(alts) + r")\b", re.I)
    spans = []
    for m in rx.finditer(text):
        a, b = max(0, m.start() - window), min(len(text), m.end() + window)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    batches, cur = [], ""
    for a, b in spans:
        piece = text[a:b].strip()
        if cur and len(cur) + len(piece) + 7 > max_chars:
            batches.append(cur)
            cur = ""
        cur += ("\n[...]\n" if cur else "") + piece
    if cur:
        batches.append(cur)
    return {"n_passages": len(spans), "chars_kept": sum(b - a for a, b in spans),
            "chars_total": len(text), "batches": batches}


TOOLS.append(gather_batches)


class Evidence(BaseModel):
    events: list[str] = Field(description="what happens to or with the person here, in order, one short line each")
    traits: list[Trait]
    relationships: list[Relationship]
    last_mood: str = Field(description="the person's mood at the end of these passages")


SUB_INSTRUCTION = (
    "These are passages from a novel, in reading order, each around a mention of {who} "
    "(aliases {aliases}). Read them all (print the context once), then FINAL what they show about "
    "{who}: events (short, in order), durable traits and relationships each with a SHORT quote "
    "copied verbatim from the passages, and last_mood. Use only these passages. Do not write "
    "verification code; quotes are checked afterwards. Two cells: read, then FINAL.")

FOLD_WORKFLOW = """You update a character profile from a long text. Follow this workflow; it is designed to be cheap.
1. One cell: g = gather_batches(context["context"]["new_text"], context["context"]["names"]) ; print only g["n_passages"], g["chars_kept"], g["chars_total"], len(g["batches"]). Never print the text or the batches.
2. One cell: results = await batch_llm_query(*[llm_query(b, instruction=context["context"]["sub_instruction"], schema=context["context"]["sub_schema"]) for b in g["batches"]]) ; print only a short summary (counts, first few event lines).
3. One cell: write the updated profile from context["context"]["prior_profile"] plus the results, in reading order, following the task rules, and FINAL it. Take evidence quotes from the results only. Do not re-read the text and do not verify quotes with code: they are checked afterwards, ignoring whitespace.
If a cell fails, fix only the failing line; never rewrite the whole answer."""


def rlm_fold(book, character, aliases, offsets, cfg, log=None, margin=T.FOLD_MARGIN):
    """Same contract as trajectory.fold(cut='scene'), minus the FOLD_CAP truncation: the RLM gets the
    full gap and reads every passage around the person (workflow in the root system prompt)."""
    names = [character] + list(aliases or [])
    first = character.split()[0]
    if first not in names and len(first) > 2:
        names.append(first)
    sub_schema = Evidence.model_json_schema()
    states, prev, prev_p, read = [], dict(T._EMPTY_STATE), 0, []
    for i, p in enumerate(offsets):
        end = T.scene_cut(book, p, margin)
        gap = unwrap(book[prev_p:max(prev_p, end)])
        read.append(len(gap))
        out = None
        if gap.strip():
            slot = "<<the new text is context['context']['new_text']; follow the workflow>>"
            task = T.fold_prompt(character, aliases, prev, slot, i == 0)
            ctx = {"new_text": gap, "names": names, "prior_profile": prev,
                   "sub_instruction": SUB_INSTRUCTION.format(who=character, aliases=aliases),
                   "sub_schema": sub_schema}
            out = _run(task, ctx, Profile, cfg, log, instruction=FOLD_WORKFLOW)
        state = out if isinstance(out, dict) and "traits_so_far" in out else dict(prev)
        if not state.get("backstory_so_far"):
            state["backstory_so_far"] = prev.get("backstory_so_far", "")
        states.append(state)
        prev, prev_p = state, p
    return states, read


# ---------- corpus driver ----------
# The 12 little-read novels of the scored novel set (paper §4.1), two people each, same cast as v3.
OBSCURE = ["across_the_chasm", "days_journey", "desolate_splendour", "eighth_year",
           "marriage_of_susan", "partners_of_the_tide", "possession_delaroche", "servant_of_reality",
           "taming_of_nan", "the_pest", "the_tide_cram", "truthful_jane"]


def main():
    import argparse, json, threading, time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from persona_bench.book_utils import load_book

    ap = argparse.ArgumentParser(description="Build the RLM version of the novel trajectory corpus.")
    ap.add_argument("--books", default=",".join(OBSCURE))
    ap.add_argument("--model", default="google/gemini-4-argon", help="root agent + direct calls")
    ap.add_argument("--sub-model", default=SUB_MODEL)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=32, help="direct-call threads per character")
    ap.add_argument("--char-concurrency", type=int, default=24,
                    help="characters processed at once; each RLM run fans out further inside")
    ap.add_argument("--fork-budget", type=float, default=6.0)
    ap.add_argument("--fold-budget", type=float, default=3.0)
    ap.add_argument("--tag", default="rlm")
    a = ap.parse_args()

    client, lock, t0 = T._client(), threading.Lock(), time.time()
    jobs, outs = [], {}
    for slug in [b.strip() for b in a.books.split(",") if b.strip()]:
        path_book = f"datasets/literature_obscure/{slug}.txt"
        book = load_book(path_book, strip=True)
        v3 = json.load(open(T.state_path(path_book, a.model, "v3")))
        assert T.book_sha(book) == v3["book_sha"], f"{slug}: book differs from v3"
        out_path = T.state_path(path_book, a.model, a.tag)
        out = (json.load(open(out_path)) if os.path.exists(out_path) else
               {"book": path_book, "book_sha": v3["book_sha"], "model": a.model,
                "sub_model": a.sub_model, "engine": "rlm",
                "params": {"steps": a.steps, "anchors": "rlm-fork", "fold": "rlm-full-gap",
                           "fold_margin": T.FOLD_MARGIN, "fold_cut": "scene"},
                "narration": v3.get("narration"), "protagonist": v3.get("protagonist"),
                "usage": T._new_usage(), "rlm_usage": [], "characters": {}})
        outs[out_path] = out
        for nm, c in v3["characters"].items():
            if nm in out["characters"]:
                print(f"{slug}: {nm} already done, skipping")
                continue
            jobs.append((slug, book, out_path, nm, c))
    print(f"{len(jobs)} characters to build | root {a.model} | sub {a.sub_model}")

    def one(job):
        slug, book, out_path, nm, c = job
        al, log, meta = c.get("aliases", []), [], {}
        fcfg = make_cfg(a.model, a.sub_model, budget=a.fork_budget, max_calls=150)
        dcfg = make_cfg(a.model, a.sub_model, budget=a.fold_budget, max_calls=80)

        def fork_fn(bk, ch, als, k):
            forks, meta["fork_stats"] = rlm_find_forks(bk, ch, als, k, fcfg, log=log)
            return forks

        def fold_fn(bk, ch, als, offsets):
            states, meta["fold_read"] = rlm_fold(bk, ch, als, offsets, dcfg, log=log)
            return states

        traj, nwin, usage = T.walk_character(client, a.model, book, nm, al,
                                             c.get("is_narrator", False), a.steps, a.workers,
                                             fork_fn=fork_fn, fold_fn=fold_fn)
        cost = sum(((r.get("usage") or {}).get("cost") or 0) for r in log)
        with lock:
            out = outs[out_path]
            out["characters"][nm] = {"aliases": al, "is_narrator": c.get("is_narrator", False),
                                     "role": c.get("role", "?"), "n_windows": nwin, "usage": usage,
                                     "rlm_cost": cost, **meta, "trajectory": traj}
            out["rlm_usage"] += log
            for k_ in out["usage"]:
                out["usage"][k_] += usage[k_]
            tmp = out_path + ".tmp"
            json.dump(out, open(tmp, "w"), indent=2)
            os.replace(tmp, out_path)
        lf = sum(t["checkpoint_grounding"]["leak_free"] for t in traj)
        gq = sum(t["eval_item"]["gold_quote_grounded"] for t in traj)
        return (f"{slug}: {nm} -> {len(traj)} beats, leak-free {lf}, gold grounded {gq}, "
                f"forks {meta.get('fork_stats')}, read {sum(meta.get('fold_read', []) or [0]):,} "
                f"chars, RLM ${cost:.2f}, {time.time() - t0:.0f}s")

    with ThreadPoolExecutor(max_workers=a.char_concurrency) as ex:
        futs = {ex.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            slug, _, _, nm, _ = futs[f]
            try:
                print(f.result(), flush=True)
            except Exception as e:                      # one character failing must not stop the rest
                print(f"{slug}: {nm} FAILED: {type(e).__name__}: {e}", flush=True)
    total = sum(c.get("rlm_cost", 0) for o in outs.values() for c in o["characters"].values())
    print(f"done in {time.time() - t0:.0f}s | RLM cost across saved characters ${total:.2f}")


if __name__ == "__main__":
    main()
