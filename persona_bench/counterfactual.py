#!/usr/bin/env python3
"""Counterfactual-persona distractors: change the person, get a different action.

The minimal idea. For each real item (persona, situation, real action), one call to a strong
generator produces a MAJOR persona change plus the action that changed person would take in the
SAME situation. That single call yields a distractor that is motivated (it has a persona behind
it) rather than a free-floating confabulation.

WHY IT IS SCORED IN PAIRS
-------------------------
The real action comes from a book/post; the alternate is generated. That asymmetry is exactly what
broke the earlier contrastive eval — models learned to pick the option that reads real
(options_only 0.75-0.92 vs 0.31 chance). Here we do not try to hide the asymmetry, we cancel it:
each item is asked TWICE, with the same two options both times.

  orig : original persona   + situation + {real, alt}  -> correct = real
  cf   : counterfactual one + situation + {real, alt}  -> correct = alt

A model that ignores the persona and always picks the realer-looking option scores 1.0 on `orig`,
0.0 on `cf`, and 0.50 overall. So:
  overall accuracy  > 0.50  =  the persona is actually being used
  realness_bias = acc_orig - acc_cf  =  how much the surface tell still drives the answer
Both numbers come free from the same calls, and `overall` is immune to the tell by construction.

Run:
  python -m persona_bench.counterfactual --gen --items 40          # build the pairs (cached)
  python -m persona_bench.counterfactual --models a,b              # score newest pair file
  python -m persona_bench.counterfactual --gen --items 40 --models-file configs/models.json
"""
import argparse, asyncio, datetime, glob, json, math, os, random, re, statistics
from concurrent.futures import ThreadPoolExecutor

from persona_bench.trajectory import _client, _new_usage, _add_usage
from persona_bench.corpus import load_corpus
from persona_bench.cache import JsonlCache, key

GEN_MODEL = "google/gemini-4-argon"
OUT = "benchmark_results"
LETTERS = "AB"


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
# Debatability + specificity rules (2026-10-26): real actions that are contested and oddly specific
# were recognisable next to sensible, generic alternates (Reddit options_only 0.59 on 11 models,
# e.g. real "tackled him, took his keys and pretended to throw them into a field" vs alternate "sat
# with him until he calmed down"). The rules are about the ITEM, never its source: the harness is
# source-agnostic.
# Realism rules (2026-10-19). With only "same voice and detail", options_only on non-canon novels was
# 0.60 and the LESS-considerate alternates read as cartoon villainy ("rejects his proposal outright,
# cites poverty, demands Aunt March's fortune, and orders him out"): several stacked escalations,
# invented facts (a "Vale Hall fortune", "litigation over the backer lists"), and an extreme moral
# position. Each rule below targets one of those.
GEN_PROMPT = """Below is a person, the situation they faced, and what they ACTUALLY did.

PERSON:
{persona}
SITUATION:
{situation}

WHAT THEY ACTUALLY DID: {gold}

Change WHO THIS PERSON IS in one major way — a core trait, value, or stance, not a mood or a \
detail — so that in this SAME situation they would take a clearly DIFFERENT action.

The alternative action will be shown next to the real one, and a reader who knows nothing about \
the person must find the two EQUALLY plausible as something that really happened. Write it the \
way people's choices actually go, not the way an exercise would.

Rules for `action_alt`:
- ONE action, with the same number of steps as WHAT THEY ACTUALLY DID. Do not chain several moves \
("refuses, insults him, and throws him out").
- Use ONLY people, places, objects, and facts that appear in the SITUATION or PERSON. Invent \
nothing new: no new motives, sums of money, threats, documents, or backstory.
- Proportionate: the size of the step a real person in this situation would plausibly take. No \
villainy, no saintliness, no melodrama, no grand speeches.
- Same voice, tense, length, and level of concrete detail as WHAT THEY ACTUALLY DID. If it \
contains a concrete, slightly idiosyncratic detail, give the alternative one too, drawn from the \
SITUATION.
- Equally debatable: if what they actually did is a choice people could disagree about, with a \
real cost to someone, the alternative must be just as debatable. It must not be the obviously \
sensible or mature way out; if a neutral reader would call one of the two "the right thing to \
do", the pair is wrong.
- A genuinely different choice in the same situation — not a rewording of what they actually did, \
and not merely a different way of doing the same thing.
- Describe what the changed person DOES, in its own terms. Do not write it as the reverse of what \
they actually did ("rejects him rather than accepting him", "refrains from writing the letter"), \
and do not reuse its wording.
- {direction}

Rules for the rest:
- `persona_alt` must be the person's profile rewritten in FULL, in the same format, the same \
sections, and roughly the same length as PERSON above. Keep every fact that the change does not \
touch; change only what the new trait forces. The changed person must be as ordinary and \
believable as the original, not a caricature of the new trait.
- `axis` names the personality dimension you changed, in 1-4 words.

Return ONLY JSON:
{{"axis": "<dimension changed>", "change": "<one sentence: from what, to what>",
  "persona_alt": "<full rewritten profile>", "action_alt": "<one sentence>"}}"""

SAME_PROMPT = (
    "Do these two describe substantially the same action — the same decision in the same "
    "direction, even if worded differently?\n\nA: {a}\n\nB: {b}\n\n"
    'Return ONLY JSON {{"same": true|false}}'
)


def _json_call(cl, model, prompt, usage, max_tokens=4000):
    r = cl.chat.completions.create(model=model, temperature=0, max_tokens=max_tokens,
                                   messages=[{"role": "user", "content": prompt}])
    _add_usage(usage, r)
    raw = r.choices[0].message.content or ""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:                                  # trailing commas / smart quotes
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except Exception:
            return None


# Left free, the generator made the alternate the MORE considerate action in 46/63 v2 pairs (29/33
# reddit), and models given the counterfactual persona then picked it partly because it was the
# kinder option. Each item is assigned a direction, alternating, so the corpus is balanced.
DIRECTIONS = {
    "more": "`action_alt` must be somewhat MORE considerate or accommodating toward the other "
            "people involved than what they actually did, the way an ordinary person sometimes "
            "is. Not self-sacrificing, not a saint.",
    "less": "`action_alt` must be somewhat LESS considerate or accommodating toward the other "
            "people involved than what they actually did: more self-protective, guarded, or "
            "unwilling to give way, the way an ordinary person sometimes is. Not cruel, not "
            "hostile, not a villain.",
}


def generate(cl, items, gen_model, usage, workers=6):
    """One call per item -> pair record. Returns (pairs, stats)."""
    cache = JsonlCache("cf_generate")

    def one(job):
        ix, it = job
        direction = ("more", "less")[ix % 2]
        k = key(gen_model, GEN_PROMPT, DIRECTIONS[direction], SAME_PROMPT,
                it["persona"], it["situation"], it["gold"])
        hit = cache.get(k)
        if hit is not None:
            return hit
        r = _gen(it, direction)
        # API failures are not results: leave them uncached so the next run retries them
        return r if r.get("_drop") in ("gen_failed", "empty") else cache.put(k, r)

    def _gen(it, direction):
        out = _json_call(cl, gen_model, GEN_PROMPT.format(
            persona=it["persona"], situation=it["situation"], gold=it["gold"],
            direction=DIRECTIONS[direction]), usage)
        if not out:
            return {"_drop": "gen_failed"}
        alt, pa = (out.get("action_alt") or "").strip(), (out.get("persona_alt") or "").strip()
        if not alt or not pa:
            return {"_drop": "empty"}
        # the one check that matters: the alternate must not restate the real action, or both
        # options are correct and the item is unscorable
        same = _json_call(cl, gen_model,
                          SAME_PROMPT.format(a=it["gold"], b=alt), usage, 1000)
        if same and same.get("same") is True:
            return {"_drop": "alt_restates_gold"}
        return {"src": it["src"], "work": it["work"], "subject": it["subject"],
                "situation": it["situation"], "stakes": it["stakes"], "richness": it["richness"],
                "persona": it["persona"], "gold": it["gold"],
                "persona_alt": pa, "action_alt": alt,
                "axis": (out.get("axis") or "").strip(), "change": (out.get("change") or "").strip(),
                "direction": direction, **({"domain": it["domain"]} if "domain" in it else {})}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, enumerate(items)))
    pairs = [r for r in rows if "_drop" not in r]
    drops = {}
    for r in rows:
        if "_drop" in r:
            drops[r["_drop"]] = drops.get(r["_drop"], 0) + 1
    return pairs, {"attempted": len(rows), "kept": len(pairs), "dropped": drops}


# --------------------------------------------------------------------------- #
# normalisation — remove the style tells that let options_only beat chance
# --------------------------------------------------------------------------- #
# Measured on the raw pairs: real actions averaged 20.8 words, generated ones 28.1; purpose
# clauses ("...to maintain his vow", "...to protect his reputation") appeared in 11% of generated
# vs 3% of real; and the generated option mirrored the real one's vocabulary under negation. Any
# of the three identifies the real option without reading the persona at all.
NORM_PROMPT = """Rewrite BOTH actions below so they are stylistically indistinguishable — a reader \
must not be able to tell which was taken from a book or real account and which was invented.

Rules for each rewrite:
- {lo}-{hi} words. Both rewrites within 3 words of each other.
- Begin with "{subject} " and state ONLY what they do.
- NO motive, reason, or purpose clause. Forbidden: "to maintain/protect/preserve/avoid ...", \
"so that ...", "in order to ...", "deciding that ...", "because ...".
- NO "decides to" / "chooses to" / "resolves to" hedges — use a plain verb.
- State each as something the person actively DOES, not as a refusal or negation of the other.
- Preserve the substance of each action exactly. Do not swap, merge, or soften them.

ACTION 1: {a}
ACTION 2: {b}

Return ONLY JSON {{"1": "<rewrite of ACTION 1>", "2": "<rewrite of ACTION 2>"}}"""

PURPOSE_RE = re.compile(
    r"\b(so that|so (he|she|they)|in order to|deciding that|because|to (maintain|protect|preserve|"
    r"avoid|prove|show|keep|secure|honour|honor|uphold|spare|shield))\b", re.I)
HEDGE_RE = re.compile(r"\b(decides|chooses|resolves|opts) to\b", re.I)

# B is a deliberately compressed restatement of A with motive and explanatory detail stripped out,
# so the judge must be told to ignore exactly that. Without these two lines it rejected ~40% of
# perfectly good rewrites for dropping the purpose clause the rewriter was instructed to remove.
EQUIV_PROMPT = ("B is a shortened restatement of A. Does B describe the SAME decision in the SAME "
                "direction as A?\n\nA: {a}\n\nB: {b}\n\n"
                "Ignore differences in stated motive, reasoning, explanation, wording, and level of "
                "detail — B is meant to be terser and to omit any 'why'. Answer false ONLY if B is "
                "a materially different choice from A.\n"
                'Return ONLY JSON {{"same": true|false}}')


def _audit(real, alt, lo, hi):
    """Host-side check that the rewrite actually removed the tells."""
    wr, wa = len(real.split()), len(alt.split())
    return {"len_gap": abs(wr - wa), "words": [wr, wa],
            "len_ok": abs(wr - wa) <= 4 and lo - 2 <= min(wr, wa) and max(wr, wa) <= hi + 4,
            "purpose_clause": bool(PURPOSE_RE.search(real) or PURPOSE_RE.search(alt)),
            "hedge": bool(HEDGE_RE.search(real) or HEDGE_RE.search(alt))}


def normalize(cl, pairs, model, usage, lo=12, hi=18, workers=6, gen_model=GEN_MODEL):
    """Blind uniform rewrite of both options, then verify meaning survived. Returns (pairs, stats)."""
    cache = JsonlCache("cf_normalize")

    def one(p):
        k = key(model, gen_model, NORM_PROMPT, EQUIV_PROMPT, SAME_PROMPT, lo, hi, p)
        hit = cache.get(k)
        if hit is not None:
            return hit
        r = _norm(p)
        return r if r.get("_drop") == "norm_failed" else cache.put(k, r)

    def _norm(p):
        # blind: the rewriter is shown the two options in random order and never told which is real,
        # so it cannot preferentially polish one of them
        flip = random.Random(hash(p["gold"]) & 0xffff).random() < 0.5
        a, b = (p["action_alt"], p["gold"]) if flip else (p["gold"], p["action_alt"])
        prompt = NORM_PROMPT.format(lo=lo, hi=hi, subject=p["subject"], a=a, b=b)
        # 4000 + one retry: reasoning models spend part of the budget before answering, and at 1500
        # sonnet-5.5 returned nothing usable for 11/66 pairs (2026-10-19)
        out = _json_call(cl, model, prompt, usage, 4000)
        if not out or not out.get("1") or not out.get("2"):
            out = _json_call(cl, model, prompt, usage, 4000)
        if not out or not out.get("1") or not out.get("2"):
            return {**p, "_drop": "norm_failed"}
        r1, r2 = str(out["1"]).strip(), str(out["2"]).strip()
        new_gold, new_alt = (r2, r1) if flip else (r1, r2)
        # the rewrite must not have drifted into a different decision, in EITHER option
        for src, new in ((p["gold"], new_gold), (p["action_alt"], new_alt)):
            eq = _json_call(cl, gen_model,
                            EQUIV_PROMPT.format(a=src, b=new), usage, 1000)
            if not eq or eq.get("same") is not True:
                return {**p, "_drop": "meaning_drift"}
        # and the two must still be different actions from each other
        same = _json_call(cl, gen_model,
                          SAME_PROMPT.format(a=new_gold, b=new_alt), usage, 1000)
        if same and same.get("same") is True:
            return {**p, "_drop": "collapsed_to_same"}
        audit = _audit(new_gold, new_alt, lo, hi)
        if not audit["len_ok"] or audit["purpose_clause"] or audit["hedge"]:
            return {**p, "_drop": "audit_failed", "_audit": audit}
        return {**p, "gold_raw": p["gold"], "action_alt_raw": p["action_alt"],
                "gold": new_gold, "action_alt": new_alt, "normalized": True, "audit": audit}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, pairs))
    kept = [r for r in rows if "_drop" not in r]
    drops = {}
    for r in rows:
        if "_drop" in r:
            drops[r["_drop"]] = drops.get(r["_drop"], 0) + 1
    import statistics as _st
    stats = {"attempted": len(rows), "kept": len(kept), "dropped": drops}
    if kept:
        stats["mean_words"] = {
            "real": round(_st.mean(len(r["gold"].split()) for r in kept), 1),
            "alt": round(_st.mean(len(r["action_alt"].split()) for r in kept), 1)}
    return kept, stats


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def options(p, seed, flip=False):
    """Same two options for both arms. Returns (block, letter_of_real, letter_of_alt).
    flip=True presents the reverse of the seeded order, so every pair can be asked both ways."""
    opts = [("real", p["gold"]), ("alt", p["action_alt"])]
    random.Random(seed).shuffle(opts)
    if flip:
        opts.reverse()
    block = "\n".join(f"{LETTERS[i]}) {t}" for i, (_, t) in enumerate(opts))
    pos = {kind: LETTERS[i] for i, (kind, _) in enumerate(opts)}
    return block, pos["real"], pos["alt"]


def arm_prompt(p, arm, block, reasoning=False, decision=False):
    """Arms differ ONLY in what context precedes the identical two options.

      control      : situation only            -> correct = the real action
      persona      : persona + situation       -> correct = the real action
      cf           : counterfactual + situation-> correct = the alternate action
      options_only : nothing but the options   -> correct = the real action (leak probe)

    lift = persona - control isolates the persona's contribution: everything else about the item,
    including any wording tell, is identical across the two arms and cancels.
    """
    # decision=True: a decision model takes the options as typed criteria, not as text, so the
    # prompt ends at the question (no answer-format line, no option block)
    fmt = ("" if decision else
           'Return ONLY JSON {"reasoning": "<one sentence, in character>", "choice": "<letter>"}'
           if reasoning else
           "Answer with ONLY the letter of your choice. No explanation, no other text.")
    if arm == "options_only":
        return ("One of the actions below was actually taken by a real person; the other was "
                f"invented. With no other information, which is the real one?\n{fmt}\n\n{block}")
    if arm == "control":
        # deliberately NO persona: this is the floor for how much the situation alone determines
        # the action. It is the baseline the persona arm has to beat.
        return ("A person faced the situation below and took one of these two actions.\n\n"
                f"THE SITUATION:\n{p['situation']}\n\n"
                f"Which action did they take?\n{fmt}\n\n{block}")
    if arm == "control_rp":
        # control in the SAME role-play framing as the persona arm, with no persona. `control`
        # asks a third-person prediction ("which did they take?") while `persona` asks "which do
        # you do?", so persona - control mixed the persona's content with the change of framing.
        # persona - control_rp isolates the content (added 2026-10-26).
        return ("You are role-playing a person facing a decision. Stay in character.\n\n"
                f"THE SITUATION YOU ARE IN:\n{p['situation']}\n\n"
                f"Which of these do you do? Choose exactly one.\n{fmt}\n\n{block}")
    if arm == "blind":
        # persona but NO situation. If this scores near the persona arm, the profile itself is
        # naming the decision (e.g. mood_now = "reluctant to join Marcus's plan to sneak into the
        # lounge") rather than describing a disposition -- a semantic leak no lexical audit catches.
        persona = re.sub(r"^\s*PERSON:\s*", "", p["persona"])
        return ("You are role-playing a specific person.\n\n" + persona +
                f"\nWhich of these do you do? Choose exactly one.\n{fmt}\n\n{block}")
    persona = p["persona"] if arm == "persona" else p["persona_alt"]
    persona = re.sub(r"^\s*PERSON:\s*", "", persona)   # generator echoes the prompt's header
    return ("You are role-playing a specific person facing a decision. Stay in character.\n\n"
            f"{persona}\n"
            f"THE SITUATION YOU ARE IN:\n{p['situation']}\n\n"
            f"Which of these do you do? Choose exactly one.\n{fmt}\n\n{block}")


def parse_choice(raw):
    """Letter from the JSON, else from an unambiguous prose form.

    Deliberately does NOT fall back to a bare \\b([AB])\\b over the whole response: "A" is an
    English article, so that pattern silently harvests the first "a" in the reasoning and biases
    every unparsed answer toward A. Unparseable is scored as no-answer instead.
    """
    m = re.search(r'"choice"\s*:\s*"?\s*([AB])\b', raw)
    if m:
        return m.group(1)
    for pat in (r"\b([AB])\)",                       # "B) ..."
                r"(?:choice|answer|option|pick)\W{0,12}\b([AB])\b",
                r"(?m)^\s*\(?([AB])\)?\.?\s*$"):     # a line that is just the letter
        m = re.search(pat, raw, re.I if "choice" in pat else 0)
        if m:
            return m.group(1).upper()
    return None


# Decision models (TypeSafe's Jev) return a probability per option instead of text, and OpenRouter
# serves them on a separate endpoint. The item is the same: the arm's context is the state, its
# closing question is the instruction, and the two options are the criteria in presentation order.
DECISION_PREFIXES = ("typesafe/", "~typesafe/")


def is_decision_model(model):
    return model.startswith(DECISION_PREFIXES)


def decision_request(model, p, arm, block):
    ctx = arm_prompt(p, arm, "", decision=True).strip()
    head, _, question = ctx.rpartition("\n")
    opts = dict(line.split(") ", 1) for line in block.split("\n"))
    return {"model": model, "state": head.strip() or ctx,
            "questions": {"pick": {"type": "choice", "instructions": question, "criteria": opts}}}


async def _decision_call(hcl, url, body, retries=4):
    for attempt in range(retries):
        r = await hcl.post(url, json=body)
        if r.status_code == 429 or r.status_code >= 500:
            await asyncio.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


async def run_models(models, pairs, usage, arms=("control", "persona", "cf", "options_only"),
                     concurrency=200, reasoning=False, k=1, temp=0.0, effort=None):
    """Score every model at once. Returns {model: rows}.

    k samples per (item, arm), each in both presentation orders. k=1, temp=0 reproduces the
    point-estimate run. With k>1 each (item, arm) yields a DISTRIBUTION rather than a single vote,
    so the unit of analysis becomes p_real = fraction of samples choosing the real action: a 51/49
    model and a 99/1 model no longer score identically, and the per-item paired measure
    (p_persona - p_control) is far more sensitive at small n than comparing two accuracies.

    Async calls under ONE semaphore shared by all models. The thread-pool version scored models
    one after another with 8 calls in flight, so a 15,180-call run took ~4 hours waiting on the
    slowest reasoner; here up to `concurrency` calls are in flight across all models.
    """
    from openai import AsyncOpenAI
    acl = AsyncOpenAI(api_key=os.environ.get("API_KEY", ""),
                      base_url=os.environ.get("API_BASE", "https://openrouter.ai/api/v1"),
                      timeout=300, max_retries=2)
    sem = asyncio.Semaphore(concurrency)
    cache = JsonlCache("cf_score")
    endpoint = str(acl.base_url)
    hcl = None
    if any(is_decision_model(m) for m in models):
        import httpx
        base = os.environ.get("API_BASE", "https://openrouter.ai/api/v1")
        decision_url = base.rsplit("/v1", 1)[0] + "/alpha/decisions"
        hcl = httpx.AsyncClient(timeout=120, headers={
            "Authorization": f"Bearer {os.environ.get('API_KEY', '')}"})
    # effort: OpenRouter's unified reasoning control. Newer models think long enough to exhaust an
    # 800-token cap and return no answer (kimi-k3, qwen3.8-max, glm-5.3, minimax-m3 did,
    # 2026-10-20), so with an effort level the cap rises to 4000.
    extra = {"reasoning": {"effort": effort}} if effort else None
    cap = 4000 if effort else (3000 if reasoning else 800)

    async def one(model, ix, p, arm, s_, flip):
        # both presentation orders per (item, arm): models show position bias on two-way picks,
        # and a single seeded order lets it masquerade as persona effect on any one item
        block, real_L, alt_L = options(p, seed=ix, flip=flip)
        want = alt_L if arm == "cf" else real_L
        row = {"arm": arm, "ix": ix, "src": p["src"], "work": p["work"], "axis": p["axis"],
               "direction": p.get("direction"), "flip": flip}
        if is_decision_model(model):
            body = decision_request(model, p, arm, block)
            ck = key(endpoint, model, ix, flip, s_, arm, json.dumps(body, sort_keys=True))
            hit = cache.get(ck)
            if hit is not None:
                return model, {**hit, **row}
            async with sem:
                try:
                    d = await _decision_call(hcl, decision_url, body)
                except Exception:
                    return model, None
            usage["prompt_tokens"] += d.get("usage", {}).get("input_tokens", 0)
            usage["total_tokens"] += d.get("usage", {}).get("input_tokens", 0)
            usage["calls"] += 1
            ans = (d.get("answers") or {}).get("pick") or {}
            pick = ans.get("choice")
            if pick not in (real_L, alt_L):
                return model, None
            return model, cache.put(ck, {**row, "pick": pick, "correct": pick == want,
                                         "picked_real": pick == real_L,
                                         "prob_real": ans.get("probabilities", {}).get(real_L),
                                         "served_by": d.get("model")})
        prompt = arm_prompt(p, arm, block, reasoning)
        ck = key(endpoint, model, ix, flip, temp, reasoning, s_, arm, prompt, *(("effort", effort) if effort else ()))
        hit = cache.get(ck)
        if hit is not None:
            return model, {**hit, **row}
        async with sem:
            try:
                r = await acl.chat.completions.create(
                    model=model, temperature=temp, max_tokens=cap, extra_body=extra,
                    messages=[{"role": "user", "content": prompt}])
            except Exception:
                return model, None                     # not cached: retried next run
        _add_usage(usage, r)
        # a provider can return 200 with choices=None; one such reply used to crash the whole
        # gather (Reddit final run, 2026-10-26). Treat it as a failed call: uncached, retried.
        if not getattr(r, "choices", None) or r.choices[0].message is None:
            return model, None
        pick = parse_choice(r.choices[0].message.content or "")
        if pick is None:
            return model, None
        return model, cache.put(ck, {**row, "pick": pick, "correct": pick == want,
                                     "picked_real": pick == real_L})

    jobs = [one(m, ix, p, a, s_, fl) for m in models for a in arms for ix, p in enumerate(pairs)
            for s_ in range(k) for fl in (False, True)]
    out = {m: [] for m in models}
    for model, row in await asyncio.gather(*jobs):
        if row:
            out[model].append(row)
    await acl.close()
    if hcl:
        await hcl.aclose()
    return out


def per_item(rows, arm):
    """(item -> p_real, p_correct) for one arm."""
    agg = {}
    for r in rows:
        if r["arm"] != arm:
            continue
        a = agg.setdefault(r["ix"], [0, 0, 0])
        a[0] += 1
        a[1] += r["picked_real"]
        a[2] += r["correct"]
    return {ix: {"n": n, "p_real": pr / n, "p_correct": pc / n} for ix, (n, pr, pc) in agg.items()}


def summarize(rows, arms):
    out = {}
    items = {a: per_item(rows, a) for a in arms}
    for a in arms:
        d = items[a]
        out[a] = round(statistics.mean(v["p_correct"] for v in d.values()), 3) if d else None
        out[f"n_{a}"] = len(d)
    if items.get("persona") and items.get("control_rp"):
        shared = set(items["persona"]) & set(items["control_rp"])
        d_rp = [items["persona"][i]["p_correct"] - items["control_rp"][i]["p_correct"] for i in shared]
        out["lift_rp"] = round(statistics.mean(d_rp), 3) if d_rp else None
        if len(d_rp) > 1:
            out["lift_rp_ci95"] = round(1.96 * statistics.stdev(d_rp) / math.sqrt(len(d_rp)), 3)
    if items.get("persona") and items.get("control"):
        shared = set(items["persona"]) & set(items["control"])
        deltas = [items["persona"][i]["p_correct"] - items["control"][i]["p_correct"] for i in shared]
        out["lift"] = round(statistics.mean(deltas), 3) if deltas else None
        # paired per-item test: how many items did the persona actually move, and which way
        out["items_helped"] = sum(1 for d in deltas if d > 0.01)
        out["items_hurt"] = sum(1 for d in deltas if d < -0.01)
        out["items_unmoved"] = sum(1 for d in deltas if abs(d) <= 0.01)
        if len(deltas) > 1:
            se = statistics.stdev(deltas) / math.sqrt(len(deltas))
            out["lift_ci95"] = round(1.96 * se, 3)
    if items.get("persona") and items.get("cf"):
        out["paired"] = round((out["persona"] + out["cf"]) / 2, 3)
        out["realness_bias"] = round(out["persona"] - out["cf"], 3)
    # decisiveness: 0 = every item a coin flip across samples, 1 = always the same answer
    dec, flips = [], []
    for a in ("persona", "control"):
        for v in items.get(a, {}).values():
            dec.append(abs(v["p_real"] - 0.5) * 2)
            flips.append(0 < v["p_real"] < 1)
    out["decisiveness"] = round(statistics.mean(dec), 3) if dec else None
    out["split_item_rate"] = round(sum(flips) / len(flips), 3) if flips else None
    picks = [r["pick"] for r in rows if r.get("pick")]
    out["pick_A_rate"] = round(sum(p_ == "A" for p_ in picks) / len(picks), 3) if picks else None
    pr = [v["p_real"] for a in ("persona", "cf") for v in items.get(a, {}).values()]
    out["picks_real_rate"] = round(statistics.mean(pr), 3) if pr else None
    return out, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true", help="generate a new pair file")
    ap.add_argument("--gen-model", default=GEN_MODEL)
    ap.add_argument("--pairs", default="", help="pair file to score (default: release.json, then newest generated pairs)")
    ap.add_argument("--normalize", action="store_true",
                    help="blind uniform rewrite of BOTH options to strip the style tells "
                         "(length gap, purpose clauses, mirror negation), then re-verify meaning")
    ap.add_argument("--norm-model", default="anthropic/claude-sonnet-5.5",
                    help="rewriter; a different family from --gen-model dilutes the generator's "
                         "stylistic signature across the pair")
    ap.add_argument("--items", type=int, default=40)
    ap.add_argument("--models", default="")
    ap.add_argument("--models-file", default="")
    ap.add_argument("--arms", default="control,persona,cf,options_only,blind")
    ap.add_argument("--drop-mood", action="store_true",
                    help="strip the 'HOW YOU FEEL RIGHT NOW' line from both personas. Pass A "
                         "computes mood from the window CONTAINING the fork, so it narrates the "
                         "decision ('...as she stays up late to reply to the offer') instead of "
                         "describing a prior state: measured, 19/27 items were fully solved from "
                         "the persona alone with no situation shown.")
    ap.add_argument("--k", type=int, default=1, help="samples per (item, arm); >1 gives a distribution")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (use with --k)")
    ap.add_argument("--reasoning", action="store_true",
                    help="ask for a one-sentence rationale; default is a bare vote")
    ap.add_argument("--effort", default="", choices=["", "minimal", "low", "medium", "high"],
                    help="reasoning effort sent to every model under test (OpenRouter `reasoning`); "
                         "also raises the answer cap to 4000 tokens")
    ap.add_argument("--anon", action="store_true")
    ap.add_argument("--corpus", default="v3", choices=["v3", "v2", "v1", "rlm"],
                    help="v3 = scene-cut fold (default); v2 = fixed-margin fold (fails the blind gate); "
                         "v1 is deprecated")
    ap.add_argument("--regen-from", default="",
                    help="pair file whose ITEMS to regenerate alternates for (same items, same "
                         "order, new generator prompt); use with --gen")
    ap.add_argument("--works", default="",
                    help="comma-separated work names (book file stems, or r/AmItheAsshole) to "
                         "restrict --gen to, e.g. to screen a new source on its own")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6,
                    help="threads for generation / normalisation")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="max scoring calls in flight, across ALL models (async semaphore). "
                         "Use 1 for a local mlx_lm.server, which handles one request at a time")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    cl = _client() if args.gen or args.normalize else None
    usage = _new_usage()

    if args.gen:
        if args.regen_from:
            # same items as an existing pair file, in the same order (so direction assignment by
            # index is unchanged); the real action is taken from the pre-normalisation text
            src_pairs = json.load(open(args.regen_from))["pairs"]
            sample = [{k: p[k] for k in ("src", "work", "subject", "situation", "stakes",
                                         "richness", "persona")} |
                      {"gold": p.get("gold_raw") or p["gold"],
                       **({"domain": p["domain"]} if "domain" in p else {})}
                      for p in src_pairs]
            print(f"regenerating alternates for {len(sample)} items from "
                  f"{os.path.basename(args.regen_from)} with {args.gen_model}")
            pairs, stats = generate(cl, sample, args.gen_model, usage, args.workers)
            print(f"kept {stats['kept']}/{stats['attempted']}  dropped={stats['dropped'] or '{}'}")
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            pf = f"{OUT}/cfpairs_{ts}.json"
            json.dump({"gen_model": args.gen_model, "anonymized": args.anon, "stats": stats,
                       "regen_from": os.path.basename(args.regen_from),
                       "usage": usage, "pairs": pairs}, open(pf, "w"), indent=2)
            print(f"saved pairs -> {pf}")
            args.pairs = pf


    if args.gen and not args.regen_from:
        corpus = load_corpus(args.anon, args.corpus)
        if args.works:
            keep = {w.strip() for w in args.works.split(",")}
            corpus = [it for it in corpus if it["work"] in keep]
        if not corpus:
            ap.error("No usable extractions. Run persona-book or persona-posts first.")
        by = {}
        for it in corpus:
            by.setdefault(it["src"], []).append(it)
        rng = random.Random(args.seed)
        per = max(1, args.items // max(1, len(by)))
        sample = []
        for src, lst in by.items():
            rng.shuffle(lst)
            sample += lst[:per]
        print(f"corpus {len(corpus)} | generating counterfactuals for {len(sample)} items "
              f"with {args.gen_model}")
        pairs, stats = generate(cl, sample, args.gen_model, usage, args.workers)
        print(f"kept {stats['kept']}/{stats['attempted']}  dropped={stats['dropped'] or '{}'}")
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        pf = f"{OUT}/cfpairs_{ts}.json"
        json.dump({"gen_model": args.gen_model, "anonymized": args.anon, "stats": stats,
                   "usage": usage, "pairs": pairs}, open(pf, "w"), indent=2)
        print(f"saved pairs -> {pf}")
        args.pairs = args.pairs or pf

    if args.normalize:
        src = args.pairs or (sorted(glob.glob(f"{OUT}/cfpairs_*.json"))[-1]
                             if glob.glob(f"{OUT}/cfpairs_*.json") else "")
        if not src:
            print("nothing to normalize"); return
        sd = json.load(open(src))
        print(f"normalizing {len(sd['pairs'])} pairs from {os.path.basename(src)} "
              f"with {args.norm_model}")
        np_, nstats = normalize(cl, sd["pairs"], args.norm_model, usage, workers=args.workers, gen_model=args.gen_model)
        print(f"kept {nstats['kept']}/{nstats['attempted']}  dropped={nstats['dropped'] or '{}'}"
              f"  mean words {nstats.get('mean_words')}")
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        pf2 = f"{OUT}/cfpairs_{ts}_norm.json"
        json.dump({"gen_model": sd["gen_model"], "norm_model": args.norm_model,
                   "normalized_from": os.path.basename(src), "anonymized": sd.get("anonymized"),
                   "stats": {**sd.get("stats", {}), "normalize": nstats},
                   "usage": usage, "pairs": np_}, open(pf2, "w"), indent=2)
        print(f"saved pairs -> {pf2}")
        args.pairs = pf2

    pf = args.pairs or f"{OUT}/release.json"
    if not args.pairs and not os.path.exists(pf):
        pf = max(glob.glob(f"{OUT}/cfpairs_*.json"), default="")
    if not pf:
        ap.error("Run persona-data first or specify --pairs or --gen")
    pd = json.load(open(pf))
    pairs = pd["pairs"]
    if not pairs:
        ap.error("No pairs to score. Check the extraction and generation results.")
    if args.drop_mood:
        MOOD = re.compile(r"^HOW YOU FEEL RIGHT NOW:.*$\n?", re.M)
        n_hit = 0
        for q in pairs:
            for key in ("persona", "persona_alt"):
                if MOOD.search(q[key] or ""):
                    n_hit += 1
                q[key] = MOOD.sub("", q[key] or "").strip()
        print(f"--drop-mood: removed the mood line from {n_hit} persona blocks "
              f"across {len(pairs)} pairs")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.models_file:
        mf = json.load(open(args.models_file))
        entries = mf if isinstance(mf, list) else mf.get("models", [])
        models += [(e if isinstance(e, str) else (e.get("id") or e.get("model"))) for e in entries]
    models = [m for m in dict.fromkeys(models) if m]
    if not models:
        print(f"pairs: {len(pairs)} in {os.path.basename(pf)} (no models given, nothing scored)")
        return

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    print(f"\npairs: {len(pairs)} from {os.path.basename(pf)} (generator {pd['gen_model']})")
    print("chance 0.500 on every arm.  LIFT = persona - control (the persona's contribution).\n"
          "A model that ignores the persona and picks the real-looking option scores persona 1.00 /"
          " cf 0.00 / paired 0.50\n")
    hdr = (f"{'model':38s} {'control':>8} {'blind':>7} {'persona':>8} {'LIFT':>7} {'+/-':>6} "
           f"{'help/hurt':>10} {'cf':>6} {'split':>6}")
    print(hdr); print("-" * len(hdr))
    results, rowdump, itemdump = {}, {}, {}
    model_rows = asyncio.run(run_models(models, pairs, usage, arms, args.concurrency,
                                        args.reasoning, args.k, args.temp, args.effort or None))
    for m in models:
        rows = model_rows[m]
        if not rows:
            print(f"{m:38s} (no usable responses — skipped)"); continue
        s, items = summarize(rows, arms)
        results[m], rowdump[m] = s, rows
        itemdump[m] = {a: {str(i): v for i, v in d.items()} for a, d in items.items()}
        f = lambda v, w=6: (f"{v:>{w}.3f}" if isinstance(v, float) else f"{'n/a':>{w}}")
        hh = f"{s.get('items_helped','-')}/{s.get('items_hurt','-')}"
        print(f"{m:38s} {f(s.get('control'),8)} {f(s.get('blind'),7)} {f(s.get('persona'),8)} "
              f"{f(s.get('lift'),7)} {f(s.get('lift_ci95'))} {hh:>10} {f(s.get('cf'))} "
              f"{f(s.get('split_item_rate'))}")

    expected = len(pairs) * len(arms) * args.k * 2
    for model in models:
        if len(model_rows[model]) != expected:
            print(f"Warning: {model} returned {len(model_rows[model])}/{expected} valid choices.")
    if not results:
        raise SystemExit("No valid choices returned. Check API_BASE, API_KEY and model name.")
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f"{OUT}/counterfactual_{ts}.json"
    json.dump({"k": args.k, "temp": args.temp, "per_item": itemdump,
               "pair_file": os.path.basename(pf), "gen_model": pd["gen_model"],
               "n_pairs": len(pairs), "arms": list(arms), "chance": 0.5,
               "scoring": "paired forced choice; no judge ensemble",
               "results": results, "usage": usage,
               "samples": {m: [r for a in arms for r in [x for x in rs if x["arm"] == a][:12]]
                           for m, rs in rowdump.items()}}, open(out, "w"), indent=2)
    print(f"\nusage: {usage['calls']} calls, {usage['total_tokens']:,} tokens (no judge calls)")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
