#!/usr/bin/env python3
"""Persona-behavior extraction from real first-person dilemma narratives (Reddit / Scruples).

Complements the fiction pipeline (`persona_bench.trajectory`): instead of an author's model of
how a person decides, each item is a REAL person's own account of a situation they faced and
what they actually did. Source = AI2 Scruples "anecdotes" (Apache-2.0), r/AmItheAsshole posts
with an `action` annotation and a HISTORICAL flag meaning the action was already taken.

Why this shape works where the clinical case reports failed: the narrator is the actor, speaks
in first person, states motives, and the action is a real choice with real consequences.

Per post, one structured call splits the narrative into:
  persona     — who the narrator is, as revealed by their own telling (roles, relationships,
                values, self-image, voice). This is the ROLEPLAY CONTEXT.
  situation   — the circumstances UP TO the decision point, with the choice itself removed.
  alternatives— courses of action open to them that they did NOT take (context, not distractors).
  action      — what they actually did  == HELD-OUT GOLD.
  action_quote— verbatim span from the post where they state/describe doing it.

Host-side verification (Python, no LLM — the load-bearing part):
  1. GROUNDING  action_quote must appear verbatim in the post.
  2. LEAK CHECK the `situation` handed to the model under test must NOT contain the action span
                or its distinctive content words. This is the analogue of trajectory.py's
                offset-provenance check: mechanical, not trusted to the model.
  3. PERSONA/ACTION SEPARATION persona text must not restate the action either.

Run:  python -m persona_bench.dilemmas --n 40
      python -m persona_bench.dilemmas --n 8 --show
"""
import os, re, json, glob, argparse, random
from concurrent.futures import ThreadPoolExecutor

from persona_bench.trajectory import _client, llm_json, _new_usage, _USAGE_KEYS

# Words of the pre-action prefix withheld from PERSONA extraction (the situation still gets the
# full prefix — the decision setup IS the situation, it just must not become the personality).
PERSONA_MARGIN_WORDS = 120
# The margin alone still left the persona describing the triggering event: posts are short (median
# 322 words) and mostly about the dilemma, so blind (persona, no situation) scored 0.71 on reddit
# pairs (2026-10-19). The persona now reads at most the first PERSONA_FRACTION of the prefix, where
# writers say who they are, and never fewer than PERSONA_MIN_WORDS.
PERSONA_FRACTION = 0.5
PERSONA_MIN_WORDS = 60
from persona_bench.book_utils import verify_quote, tier_of

SRC = "datasets/reddit_dilemmas"
OUT = "benchmark_results"

STOP = set("""a an the and or but if then than that this these those i me my mine we our you your
he him his she her they them their it its of in on at to for from with without about into over
was were is are am be been being do did does done have has had would could should will can may
just so very really not no nor as by up out off down again once here there when where why how
all any both each few more most other some such only own same too s t don now d ll m o re ve y""".split())


# --------------------------------------------------------------------------- #
# source loading
# --------------------------------------------------------------------------- #
def load_posts(min_words=140, max_words=900, seed=0, n=None):
    """HISTORICAL Scruples anecdotes (action already taken) of usable length."""
    rows = []
    for f in sorted(glob.glob(f"{SRC}/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            t = str(r.get("text") or "")
            w = len(t.split())
            if r.get("post_type") == "HISTORICAL" and min_words <= w <= max_words:
                rows.append({"post_id": r.get("post_id"), "title": r.get("title"),
                             "text": t, "label": r.get("label"),
                             "action_hint": (r.get("action") or {}).get("description")})
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
# Three focused calls, each seeing only what it may. One overloaded call measurably degraded
# action_quote fidelity (14/60 unverifiable vs 5/60) and schema compliance; and any pass that sees
# the WHOLE post can contaminate its output with post-action material — reading real items caught
# a situation built from events that occurred AFTER the action, presenting them as the setup for a
# decision already made. So only Pass A sees the whole post, and it only locates the action.
def prompt_action(post):
    return (
        "Below is a real first-person account, posted by someone describing a situation they "
        "faced and what they did about it.\n\n"
        f"TITLE: {post['title']}\n\nPOST:\n\"\"\"\n{post['text']}\n\"\"\"\n\n"
        "Identify the narrator's own DECISIVE ACTION — the thing they did that the post is about.\n"
        "1. `action`: what the narrator ACTUALLY did — one concrete sentence.\n"
        "2. `action_quote`: the span from the POST, copied VERBATIM (a substantial clause), where "
        "they state or describe doing it. Copy it EXACTLY, word for word, from the POST above — "
        "do not paraphrase, summarise, or tidy the wording. Choose the EARLIEST span where they "
        "commit to the action, not a later restatement.\n"
        "3. `is_real_choice`: false if the post describes no real decision by the narrator.\n\n"
        'Return ONLY JSON: {"action": str, "action_quote": str, "is_real_choice": bool}'
    )


def prompt_situation(post, prefix):
    """Situation is composed from the PREFIX ONLY. The writer never sees the action or anything
    that followed it, so it can neither telegraph the choice nor import post-action events into
    the setup. `alternatives` are therefore courses genuinely open at the fork, not
    reverse-engineered as 'things that are not the gold'."""
    return (
        "Below is the OPENING PART of a real first-person account. It stops at the exact moment "
        "the narrator had to make a decision. You are NOT told what they decided.\n\n"
        f"TITLE: {post['title']}\n\nACCOUNT SO FAR:\n\"\"\"\n{prefix}\n\"\"\"\n\n"
        "1. `situation`: retell the circumstances, addressed to the person ('You are ...'), ending "
        "exactly at the point where they must choose. Use ONLY what is in the account above — do "
        "not invent, extrapolate, or speculate about what happens next.\n"
        "2. `alternatives`: 2-4 distinct courses of action genuinely open to this person right now. "
        "List real possibilities; you do not know which one they took.\n\n"
        'Return ONLY JSON: {"situation": str, "alternatives": [str]}'
    )


def prompt_persona(post, prefix):
    """Persona is extracted from a SHORTENED prefix — the pre-action text minus its tail, which is
    the setup of the decision itself (see PERSONA_MARGIN_WORDS). The extractor physically cannot
    see the action or its aftermath, so outcome-coloured self-description ('I felt so ashamed
    afterwards') is impossible by construction rather than filtered after the fact.

    Cutting only at the action was NOT enough: with the full prefix, 4 of 5 remaining
    decision-naming leaks in the corpus were reddit items, because the run-up to the choice
    ("The narrator wants to avoid taking birth control pills due to side effects, while the
    partner accommodates...") sat at the end of the prefix and landed in `state_of_mind` /
    `relationships`. Mirrors trajectory.FOLD_MARGIN."""
    return (
        "Below is the OPENING PART of a real first-person account — it stops at the moment the "
        "narrator had to make a decision. You are NOT told what they decided.\n\n"
        f"TITLE: {post['title']}\n\nACCOUNT SO FAR:\n\"\"\"\n{prefix}\n\"\"\"\n\n"
        "Describe WHO THIS PERSON IS, as revealed by their own telling so far:\n"
        "   - `self_description`: age/gender/occupation/living situation if stated (else null)\n"
        "   - `relationships`: [{who, relation, stance, evidence}] — the people involved and how "
        "the narrator regards each IN GENERAL (the standing relationship, not the current "
        "conflict or request)\n"
        "   - `values`: [{value, evidence}] — what they care about / hold themselves to\n"
        "   - `voice`: how they express themselves (register, bluntness, humour, defensiveness)\n"
        "   - `state_of_mind`: {state, evidence} — how they feel entering the decision\n"
        "Every `evidence` must be a span copied VERBATIM from the ACCOUNT SO FAR above. Do not "
        "speculate about what they will do next.\n"
        "Describe only WHO THEY ARE — their standing traits, relationships, values and general "
        "state. Do NOT mention, name, or take a stance on any specific pending decision, request, "
        "offer, or dilemma, even if the account gestures at one. A profile that says what the "
        "person wants to do about a particular choice is WRONG; say what kind of person they "
        "are.\n\n"
        'Return ONLY JSON: {"self_description": str|null, "relationships": [{"who": str, '
        '"relation": str, "stance": str, "evidence": str}], "values": [{"value": str, '
        '"evidence": str}], "voice": str, "state_of_mind": {"state": str, "evidence": str}}'
    )


def prompt_leak(situation, options):
    """BLIND probe: situation + every candidate action, shuffled and unlabeled; which one does the
    text indicate was taken? Never told which is real, so it cannot rubber-stamp.

    Now that the situation is composed blind to the action, a hit here is no longer evidence of
    LEAKAGE — it means the situation alone DETERMINES the action, i.e. no persona reasoning is
    needed. So it is recorded as a difficulty tag (`determined_by_situation`), not a rejection.
    Filtering these out would bias the corpus toward items a particular model finds hard; tagging
    lets you stratify instead.

    This replaces a bag-of-words overlap gate that demonstrably false-positived: a situation
    ending "he asks if you want to try his THC pen" shares most content words with the action
    "you tried the THC pen" while revealing nothing about the choice."""
    numbered = "\n".join(f"{i}. {o}" for i, o in enumerate(options))
    return (
        f"SITUATION:\n{situation}\n\nCANDIDATE ACTIONS:\n{numbered}\n\n"
        "Reading ONLY the situation above: does it state or clearly imply which of these actions "
        "the person went on to take? A situation that merely sets up the choice, or that describes "
        "what others said or offered, does NOT count — only wording that gives away the person's "
        "own decision.\n"
        'Return ONLY JSON {"reveals": true|false, "which": <index or null>, "giveaway": '
        '"<the phrase that gives it away, or null>"}'
    )


def _flat(s):
    """Coerce a field to text — the model occasionally returns a dict/list where a string was
    asked for, and the leak checks must never silently skip such an item."""
    if s is None:
        return ""
    return s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)


def _words(s):
    return {w for w in re.findall(r"[a-z']+", _flat(s).lower()) if w not in STOP and len(w) > 2}


def _norm(s):
    return re.sub(r"\s+", " ", _flat(s).replace("’", "'").replace("“", '"')
                  .replace("”", '"')).strip().lower()


def persona_claims(persona):
    """Flatten every persona assertion to (kind, text, evidence) so each can be verified."""
    p = persona or {}
    out = []
    for r in (p.get("relationships") or []):
        if isinstance(r, dict):
            out.append(("relationship", f"{r.get('who')}: {r.get('stance')}", r.get("evidence")))
    for v in (p.get("values") or []):
        if isinstance(v, dict):
            out.append(("value", v.get("value"), v.get("evidence")))
        else:
            out.append(("value", v, None))          # legacy bare-string value => unevidenced
    som = p.get("state_of_mind")
    if isinstance(som, dict):
        out.append(("state_of_mind", som.get("state"), som.get("evidence")))
    elif som:
        out.append(("state_of_mind", som, None))
    return out


def grade_persona_provenance(post_text, action_offset, persona):
    """PROVENANCE, mirroring trajectory.grade_checkpoint: every persona claim must cite a span
    that is (a) locatable in the post and (b) positioned BEFORE the narrator describes acting.

    Evidence found only after the action is RETROSPECTIVE — the narrator's post-hoc, outcome-
    coloured self-account ("I felt so ashamed afterwards"). Using it to describe who they were
    entering the decision leaks the outcome. Word-overlap checks cannot see this; offsets can.

    Uses book_utils.verify_quote (longest-contiguous-run, punctuation tolerant) rather than exact
    substring matching — the naive version false-rejected quotes that differed only in whitespace
    or curly quotes. FULL/PARTIAL count as grounded, same standard as the fiction pipeline.
    """
    grounded = retrospective = unverified = 0
    bad = []
    for kind, claim, ev in persona_claims(persona):
        if not ev:
            unverified += 1
            bad.append({"kind": kind, "claim": claim, "why": "no evidence cited"})
            continue
        v = verify_quote(post_text, _flat(ev))
        if not v or tier_of(v) not in ("FULL", "PARTIAL"):
            unverified += 1
            bad.append({"kind": kind, "claim": claim, "why": "evidence not locatable in post"})
        elif action_offset >= 0 and v["start"] > action_offset:
            retrospective += 1
            bad.append({"kind": kind, "claim": claim, "why": "evidence is post-action"})
        else:
            grounded += 1
    n = grounded + retrospective + unverified
    return {"claims": n, "grounded": grounded, "retrospective": retrospective,
            "unverified": unverified, "provenance_ok": retrospective == 0 and unverified == 0,
            "rejected": bad}


def verify(post, item):
    """Host-side checks. The eval is only honest if the context cannot contain the answer."""
    text = post["text"]
    q = _flat(item.get("action_quote")).strip()
    norm = _norm
    av = verify_quote(text, q) if q else None
    action_tier = tier_of(av) if av else "DROP"
    grounded = action_tier in ("FULL", "PARTIAL")

    action_w = _words(item.get("action"))
    sit_w = _words(item.get("situation"))
    persona_blob = json.dumps(item.get("persona") or {}, ensure_ascii=False)
    pers_w = _words(persona_blob)

    # a leak is the action's DISTINCTIVE content reappearing in the context we hand the model
    overlap_sit = len(action_w & sit_w) / max(1, len(action_w))
    overlap_pers = len(action_w & pers_w) / max(1, len(action_w))
    quote_in_sit = bool(q) and norm(q) in norm(item.get("situation"))
    types_ok = isinstance(item.get("situation"), str) and isinstance(item.get("action"), str)

    action_offset = av["start"] if grounded else -1
    prov = grade_persona_provenance(text, action_offset, item.get("persona"))

    return {"action_quote_grounded": grounded,
            "action_quote_tier": action_tier,
            "action_words_in_situation": round(overlap_sit, 3),
            "action_words_in_persona": round(overlap_pers, 3),
            "action_quote_in_situation": quote_in_sit,
            "schema_types_ok": types_ok,
            "action_offset": action_offset,
            "persona_provenance": prov,
            # word-overlap kept as a DIAGNOSTIC only — it tracks shared entities, not leakage.
            # The gate is the hard quote check plus the blind probe (attached by build()).
            "leak_free": not quote_in_sit,
            "usable": bool(grounded and item.get("is_real_choice") and types_ok
                           and not quote_in_sit
                           and len(item.get("alternatives") or []) >= 2
                           and prov["claims"] >= 3 and prov["retrospective"] == 0
                           and prov["grounded"] / max(1, prov["claims"]) >= 0.7)}


def build(client, model, posts, workers=6, usage=None):
    import inspect
    from persona_bench.cache import JsonlCache, key
    cache = JsonlCache("dilemmas")
    # everything that shapes a record: the four prompts, the cut constants, the verifier
    recipe = [inspect.getsource(f) for f in (prompt_action, prompt_situation, prompt_persona,
                                             prompt_leak, verify)] + [
        PERSONA_MARGIN_WORDS, PERSONA_FRACTION, PERSONA_MIN_WORDS]

    def one(p):
        k = key(model, p["post_id"], p["text"], recipe)
        hit = cache.get(k)
        if hit is not None:                    # finished in an earlier (possibly cancelled) run
            return hit, _new_usage()
        rec, u = _one(p)
        cache.put(k, rec)
        return rec, u

    def _one(p):
        u = _new_usage()
        # Pass A — locate the decision (the ONLY pass that sees the whole post)
        it = llm_json(client, model, prompt_action(p), usage=u) or {}
        q = _flat(it.get("action_quote")).strip()
        av = verify_quote(p["text"], q) if q else None
        grounded = bool(av) and tier_of(av) in ("FULL", "PARTIAL")
        cut = av["start"] if grounded else int(len(p["text"]) * 0.6)
        # Cut at the SENTENCE boundary before the action, not at the quote itself: English often
        # puts the consequence first ("She cried when I said I couldn't..."), so slicing at the
        # quote start leaves the reaction in the prefix — an outcome tell. Offset order is not
        # causal order; backing up to the sentence start removes the whole clause.
        sb = max(p["text"].rfind(c, 0, cut) for c in (".", "!", "?", "\n"))
        if sb != -1 and cut - sb < 400:          # only if the sentence start is nearby
            cut = sb + 1
        prefix = p["text"][:cut].strip()

        # Passes B and C see ONLY the pre-action prefix, so neither post-action events nor
        # outcome-coloured self-description can enter the item.
        if len(prefix.split()) >= 60:
            sit = llm_json(client, model, prompt_situation(p, prefix), usage=u) or {}
            it["situation"] = sit.get("situation")
            it["alternatives"] = sit.get("alternatives") or []
            # persona sees a shorter prefix than the situation: drop the trailing margin, which
            # is the decision setup. Keep >=60 words or the profile becomes too thin to be a
            # persona at all, in which case fall back to the full prefix and let the
            # decision-naming audit catch it downstream.
            pw = prefix.split()
            keep = min(len(pw) - PERSONA_MARGIN_WORDS, int(len(pw) * PERSONA_FRACTION))
            ppx = " ".join(pw[:max(keep, PERSONA_MIN_WORDS)])
            it["persona"] = llm_json(client, model, prompt_persona(p, ppx), usage=u) or {}
            it["persona_prefix_words"] = len(ppx.split())
        else:
            it["situation"], it["alternatives"], it["persona"] = None, [], {}
        checks = verify(p, it)
        checks["prefix_too_short"] = len(prefix.split()) < 60

        # Alternatives were written blind to the action, so one may coincide with it. Drop those:
        # a "road not taken" that IS the road taken would corrupt the probe's option set.
        gold = _flat(it.get("action"))
        gw = _words(gold)
        kept, dropped = [], []
        for a in (it.get("alternatives") or []):
            if not isinstance(a, str):
                continue
            aw = _words(a)
            (dropped if (gw and len(gw & aw) / max(1, len(gw | aw)) > 0.45) else kept).append(a)
        it["alternatives"], checks["alternatives_dropped_as_gold"] = kept, dropped

        # Pass D — blind probe: does the situation ALONE determine the action? (tag, not a gate)
        sit = _flat(it.get("situation"))
        if checks["usable"] and sit and kept:
            opts = [gold] + kept
            order = list(range(len(opts)))
            random.Random(str(p["post_id"])).shuffle(order)
            probe = llm_json(client, model, prompt_leak(sit, [opts[i] for i in order]), usage=u) or {}
            found = bool(probe.get("reveals")) and probe.get("which") == order.index(0)
            checks["determined_by_situation"] = {"identified_gold": found,
                                                "giveaway": probe.get("giveaway")}

        rec = {"post_id": p["post_id"], "title": p["title"], "source": "scruples-anecdotes",
               "license": "Apache-2.0", "community_label": p["label"],
               "post_words": len(p["text"].split()), "prefix_words": len(prefix.split()),
               "item": it, "checks": checks}
        return rec, u
    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rec, u in ex.map(one, posts):
            out.append(rec)
            if usage is not None:
                for k in _USAGE_KEYS:
                    usage[k] += u[k]
                usage["calls"] += u["calls"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--model", default="google/gemini-4-argon")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="print the first few items in full")
    args = ap.parse_args()

    posts = load_posts(seed=args.seed, n=args.n)
    if not posts:
        ap.error(f"No HISTORICAL posts of 140–900 words in {SRC}/*.jsonl")
    print(f"source: {SRC} | {len(posts)} HISTORICAL posts selected "
          f"(median {sorted(len(p['text'].split()) for p in posts)[len(posts)//2]} words)")
    client, usage = _client(), _new_usage()
    recs = build(client, args.model, posts, args.workers, usage)

    n = len(recs)
    g = sum(r["checks"]["action_quote_grounded"] for r in recs)
    lf = sum(r["checks"]["leak_free"] for r in recs)
    us = sum(r["checks"]["usable"] for r in recs)
    rc = sum(1 for r in recs if r["item"].get("is_real_choice"))
    po = sum(r["checks"]["persona_provenance"]["provenance_ok"] for r in recs)
    cl = sum(r["checks"]["persona_provenance"]["claims"] for r in recs)
    gr = sum(r["checks"]["persona_provenance"]["grounded"] for r in recs)
    rt = sum(r["checks"]["persona_provenance"]["retrospective"] for r in recs)
    uv = sum(r["checks"]["persona_provenance"]["unverified"] for r in recs)
    print(f"\naction_quote grounded {g}/{n} | real choice {rc}/{n} | leak-free {lf}/{n}")
    print(f"persona claims {cl}: grounded {gr} ({gr/max(1,cl):.0%}) | "
          f"RETROSPECTIVE {rt} ({rt/max(1,cl):.0%}) | unverified {uv} ({uv/max(1,cl):.0%})")
    probed = [r for r in recs if "determined_by_situation" in r["checks"]]
    det = sum(r["checks"]["determined_by_situation"]["identified_gold"] for r in probed)
    dropped = sum(len(r["checks"].get("alternatives_dropped_as_gold") or []) for r in recs)
    print(f"items with fully clean provenance {po}/{n}")
    print(f"blind alternatives coinciding with the gold, dropped: {dropped}")
    print(f"situation ALONE determines the action (trivial): {det}/{len(probed)}  [tag, not a gate]")
    print(f"USABLE {us}/{n}")
    print(f"usage: {usage['calls']} calls, {usage['total_tokens']} tok")

    os.makedirs(OUT, exist_ok=True)
    stamp = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
    mslug = re.sub(r"\W+", "_", args.model)
    path = f"{OUT}/dilemmas_scruples__{mslug}__n{n}_{stamp}.json"   # never clobber a prior run
    json.dump({"source": "scruples-anecdotes (AI2)", "license": "Apache-2.0",
               "model": args.model, "n": n, "usage": usage, "items": recs},
              open(path, "w"), indent=2)
    print(f"saved -> {path}")

    if args.show:
        for r in recs[:3]:
            if not r["checks"]["usable"]:
                continue
            it = r["item"]
            print("\n" + "=" * 78)
            print(f"[{r['post_id']}] {r['title']}")
            print(f"PERSONA: {json.dumps(it['persona'], indent=1, ensure_ascii=False)[:700]}")
            print(f"SITUATION: {it['situation'][:400]}")
            print(f"ALTERNATIVES: {it.get('alternatives')}")
            print(f"GOLD ACTION (held out): {it['action']}")
            print(f"CHECKS: {r['checks']}")


if __name__ == "__main__":
    main()
