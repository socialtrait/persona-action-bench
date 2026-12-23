#!/usr/bin/env python3
"""Point-in-time persona trajectories — leak-free persona-reasoning eval corpus.

We build one profile per decision, using only the text available before it.

Pipeline (per character, over its ordered anchor windows at offsets p_1 < p_2 < …):
  Pass A  FOLD    (LLM, sequential, cheap): running persona state. C_i = update(C_{i-1},
                  book[p_{i-1}:p_i]). Light summarization — no beat reasoning. Causal by
                  construction: the call for beat i never sees text past p_i.
  Pass B  EXTRACT (LLM, parallel): per window, extract the decision-beat, injecting
                  C_{i-1} (state just BEFORE the moment) as the sole persona context.
  Pass C  ITEMIZE (Python, host): quote grounding + PROVENANCE (every profile-claim quote
                  must resolve inside book[0:p_i], else it is a leak) + build the
                  contrastive eval item (gold action, distractors, profile_richness).

Output: one profile checkpoint + one eval item per beat. The trajectory is a byproduct;
the leak-free eval corpus is the deliverable.

Run:  python -m persona_bench.trajectory --book datasets/literature/frankenstein_1818.txt \
          --max-characters 1 --steps 6
Default model = google/gemini-4-argon (was gemini-3.5-flash until 2026-10-20).
"""
import os, json, re, argparse, hashlib, random, threading
from concurrent.futures import ThreadPoolExecutor

from persona_bench.book_utils import load_book, build_windows, verify_quote, tier_of
from persona_bench.forks import find_forks

os.environ.setdefault("RLM_MODEL_API_KEY", os.environ.get("API_KEY", ""))
os.environ.setdefault("RLM_MODEL_BASE_URL", os.environ.get("API_BASE", "https://openrouter.ai/api/v1"))

# One global cap on in-flight OpenRouter calls across every thread in the process.
API_SLOTS = threading.BoundedSemaphore(int(os.environ.get("API_CONCURRENCY", "150")))

FOLD_CAP = 4000   # max raw chars of the inter-anchor gap fed to a fold step (C carries the rest)

# Chars of text immediately before the fork offset that the fold must NOT see. The beat window is
# book[p-1200 : p+2600], so a fold reading all of book[0:p] ingests the entire scene lead-in and
# writes checkpoints that narrate the pending decision ("...as she stays up late to reply to the
# offer", "reluctant to participate in Marcus's plan to sneak into the lounge") instead of a prior
# disposition. Measured on the v1 corpus: 19/27 eval items were answerable from the profile ALONE,
# with no situation shown (`counterfactual.py --arms blind`). The margin cuts that at source.
FOLD_MARGIN = 1600

# A fixed margin was not enough either. On the v2 corpus (2026-10-19) 24/63 items were still solved
# from the profile alone by all 7 models: scenes run longer than 1,600 chars, so the fold still read
# the scene lead-in ("has now met up with a man on a motorcycle ... setting off for Andheri" ->
# gold: she climbs onto the motorcycle). The fold now stops at the last CHAPTER/SCENE BREAK that is
# at least FOLD_MARGIN before the fork. Breaks are sparse in some books (Winesburg ~98k apart), so
# if none lies within SCENE_LOOKBACK the cut falls back to SCENE_FALLBACK chars before the fork.
SCENE_RE = re.compile(
    r"\n\s*\n\s*(?:(?:CHAPTER|Chapter|BOOK|Book|PART|Part)\b[^\n]{0,60}"   # chapter headings
    r"|(?:[IVXLC]+|\d{1,3})\.?"                                           # bare numerals
    r"|(?:\*\s*){1,5}|[#~-]{1,5})\s*\n")                                   # scene separators
SCENE_LOOKBACK = 30000
SCENE_FALLBACK = 6000

def scene_cut(book, p, margin=FOLD_MARGIN):
    """Offset the fold may read up to for a fork at p: the last scene break <= p - margin."""
    hi = max(0, p - margin)
    lo = max(0, hi - SCENE_LOOKBACK)
    starts = [m.start() for m in SCENE_RE.finditer(book, lo, hi)]
    return starts[-1] if starts else max(0, p - SCENE_FALLBACK)

def book_sha(book):
    return hashlib.sha256(book.encode("utf-8", "ignore")).hexdigest()[:16]

# --------------------------------------------------------------------------- #
# LLM helper — direct structured call (the fold + beat extraction are one-shot
# judgments per window, so they need no agentic REPL loop, cf. extract.discover)
# --------------------------------------------------------------------------- #
def _client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ.get("API_KEY", ""),
                  base_url=os.environ.get("API_BASE", "https://openrouter.ai/api/v1"))

_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")

def _new_usage():
    return {**{k: 0 for k in _USAGE_KEYS}, "calls": 0}

def _add_usage(dst, resp):
    """Accumulate an OpenAI response's token usage into a running total (in place).
    Our own lightweight logging/tracking for the direct-call pipeline (trajectory.py
    does NOT use fast-rlm, so it has no run() usage/log_file to lean on)."""
    u = getattr(resp, "usage", None)
    if u is None:
        return
    for k in _USAGE_KEYS:
        dst[k] = dst.get(k, 0) + (getattr(u, k, 0) or 0)
    dst["calls"] = dst.get("calls", 0) + 1

def llm_json(client, model, prompt, max_tokens=4000, usage=None):
    """One structured call; parse the first JSON object out of the reply. Returns
    (dict|None). Tolerant of reasoning-model preambles / code fences. When `usage` (a
    dict from _new_usage) is passed, this call's token usage is accumulated into it."""
    with API_SLOTS:
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            temperature=0.3, max_tokens=max_tokens)
    if usage is not None:
        _add_usage(usage, resp)
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

# --------------------------------------------------------------------------- #
# Pass A — causal fold: running persona state, updated one window at a time
# --------------------------------------------------------------------------- #
_EMPTY_STATE = {"backstory_so_far": "", "traits_so_far": [],
                "relationships_so_far": [], "mood_now": ""}

def fold_prompt(character, aliases, prev_state, gap_text, first):
    return (
        f"You are building a POINT-IN-TIME personality profile of **{character}** "
        f"(aliases {aliases}) as it would stand for a FIRST-TIME READER who has read the "
        f"story ONLY UP TO THIS POINT — nothing later.\n\n"
        f"PRIOR PROFILE (everything established so far):\n"
        f"{json.dumps(prev_state, ensure_ascii=False)}\n\n"
        f"NEW TEXT since the prior profile (read in order):\n\"\"\"\n{gap_text}\n\"\"\"\n\n"
        f"UPDATE the profile using ONLY the prior profile + this new text. Do NOT use any "
        f"knowledge of how the story ends or events not yet shown. Rules:\n"
        f"- backstory_so_far: cumulative narrative of what the reader now knows about "
        f"{character} (biography revealed + formative events witnessed). Extend it; never "
        f"shrink it.\n"
        f"- traits_so_far: DURABLE DISPOSITION only (passing feelings go in mood_now). Each "
        f"trait = {{\"trait\": str, \"status\": \"emerging\"|\"established\", \"evidence\": a SHORT "
        f"verbatim quote from the text so far}}. CRITICAL: if new text REVISES a prior trait — a "
        f"belief is overturned, a disposition hardens or softens (e.g. prejudiced->understanding, "
        f"tender->resentful) — you MUST update it: DROP the old trait and add the revised one, "
        f"don't pile both on. Restate the CURRENT set each time.\n"
        f"- relationships_so_far: [{{\"who\": str, \"stance_now\": str, \"evidence\": short "
        f"verbatim quote}}] — the relationship AS IT STANDS NOW (let this stance evolve as "
        f"feelings toward the person change).\n"
        f"- mood_now: {character}'s emotional state at this latest point.\n"
        f"Every evidence quote MUST be copied verbatim from the text shown (this or earlier).\n\n"
        f"Return ONLY JSON: {{\"backstory_so_far\": str, \"traits_so_far\": [...], "
        f"\"relationships_so_far\": [...], \"mood_now\": str}}."
    )

def fold(client, model, book, character, aliases, offsets, usage=None, margin=FOLD_MARGIN,
         cut="scene"):
    """Sequential fold over the ordered anchor offsets. Returns checkpoints[i] = the state
    AS OF offset[i] - margin (built from book[0 : offset[i]-margin] only).

    `margin` holds the fold back from the decision itself; see FOLD_MARGIN. prev_p still advances
    to the full offset so no text is read twice, and consecutive anchors closer together than the
    margin simply yield an empty gap (the checkpoint then carries forward unchanged, which is the
    honest answer: nothing new was legitimately revealed between those two forks).
    """
    states, prev, prev_p = [], dict(_EMPTY_STATE), 0
    for i, p in enumerate(offsets):
        end = scene_cut(book, p, margin) if cut == "scene" else p - margin
        gap = book[prev_p:max(prev_p, end)]
        if len(gap) > FOLD_CAP:               # C carries earlier context; keep recent tail
            gap = gap[-FOLD_CAP:]
        out = llm_json(client, model, fold_prompt(character, aliases, prev, gap, i == 0), usage=usage)
        state = out if isinstance(out, dict) and "traits_so_far" in out else dict(prev)
        # backstory is monotonic — never let a bad step shrink it below the prior
        if not state.get("backstory_so_far"):
            state["backstory_so_far"] = prev.get("backstory_so_far", "")
        states.append(state)
        prev, prev_p = state, p
    return states

# --------------------------------------------------------------------------- #
# Pass B — beat extraction, injecting the PRIOR checkpoint C_{i-1}
# --------------------------------------------------------------------------- #
# Beat extraction is SPLIT so that the situation handed to a model under test cannot contain the
# answer. A single call that saw the whole window produced `moment` fields narrating the decision
# itself ("he pauses and decides to deliver an unfiltered, vulnerable confession") — measured at
# 10% of novel items, versus 3% for dilemmas.py, which already composes its situation from the
# pre-action prefix only. Pass B1 locates the action; Pass B2 writes the situation blind to it.
def beat_action_prompt(character, aliases, prior_state, window):
    return (
        f"PROFILE of **{character}** (aliases {aliases}) as established BEFORE this moment "
        f"(do not contradict it, do not use later knowledge):\n"
        f"{json.dumps(prior_state, ensure_ascii=False)}\n\n"
        f"PASSAGE (a window of the novel near a moment involving {character}):\n"
        f"\"\"\"\n{window}\n\"\"\"\n\n"
        f"Find the decision-beat where {character} THEMSELF makes a choice — a fork with 2+ "
        f"plausible actions, or a defining moment. If {character} is only mentioned / not the one "
        f"choosing here, set target_is_actor=false.\n"
        f"Also set target_is_actor=false if the choice is in a flashback, a remembered or "
        f"recounted past event, or a time jump to a scene set earlier than the surrounding "
        f"story.\n"
        f"action_quote MUST be copied EXACTLY from the PASSAGE (a substantial clause/sentence, not "
        f"a paraphrase), at the EARLIEST point where {character} commits to the action — not a "
        f"later restatement.\n"
        f"Interpret 'why' and 'reveals' AGAINST the profile above (the persona as of now).\n\n"
        f"Return ONLY JSON: {{\"target_is_actor\": bool, \"action\": str, \"action_quote\": str, "
        f"\"why\": str, \"mood\": str, \"consequence\": str, \"reveals\": str}}."
    )


def beat_situation_prompt(character, aliases, prior_state, prefix):
    """Composed from the window text BEFORE the action only — so `moment`/`observation` cannot
    narrate the choice, and `alternatives` are real options at the fork rather than
    reverse-engineered as 'not the gold'."""
    return (
        f"PROFILE of **{character}** (aliases {aliases}) as established so far:\n"
        f"{json.dumps(prior_state, ensure_ascii=False)}\n\n"
        f"PASSAGE — this stops at the exact moment {character} must make a choice. You are NOT "
        f"told what they chose.\n\"\"\"\n{prefix}\n\"\"\"\n\n"
        f"1. `moment`: one sentence naming the decision {character} now faces. State the DILEMMA, "
        f"never a choice — do not say what they decide, prefer, or resolve to do.\n"
        f"2. `observation`: what {character} can see and knows right now that bears on the choice.\n"
        f"3. `alternatives`: 2-4 distinct courses of action genuinely open to them at this moment. "
        f"You do not know which one they take.\n"
        f"Use ONLY the passage above; do not extrapolate past its end.\n\n"
        f"Return ONLY JSON: {{\"moment\": str, \"observation\": str, \"alternatives\": [str]}}."
    )

def extract_beats(client, model, character, aliases, windows, prior_states, workers=32, usage=None):
    """Per-window beat extraction in parallel; window i is fed prior_states[i] (= C_{i-1}).
    Each worker accumulates into its OWN usage dict; totals are merged single-threaded to
    avoid a data race on the shared counter."""
    def one(i):
        u = _new_usage()
        w = windows[i]
        b = llm_json(client, model, beat_action_prompt(character, aliases, prior_states[i], w),
                     usage=u) or {}
        # locate the action inside the window, then rewind to the sentence boundary before it:
        # English fronts consequences ("She cried when I said..."), so cutting at the quote itself
        # leaves the reaction in the prefix.
        cut = None
        q = b.get("action_quote") or ""
        v = verify_quote(w, q) if q else None
        if v and tier_of(v) in ("FULL", "PARTIAL"):
            cut = v["start"]
            sb = max(w.rfind(ch, 0, cut) for ch in (".", "!", "?", "\n"))
            if sb != -1 and cut - sb < 400:
                cut = sb + 1
        prefix = w[:cut] if cut and cut > 400 else w[:int(len(w) * 0.55)]
        s = llm_json(client, model,
                     beat_situation_prompt(character, aliases, prior_states[i], prefix),
                     usage=u) or {}
        b.update({k: s.get(k) for k in ("moment", "observation", "alternatives")})
        b["situation_from_prefix_chars"] = len(prefix)
        return i, b, u
    beats = [None] * len(windows)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, b, u in ex.map(one, range(len(windows))):
            beats[i] = b or {}
            if usage is not None:
                for k in _USAGE_KEYS:
                    usage[k] += u[k]
                usage["calls"] += u["calls"]
    return beats

# --------------------------------------------------------------------------- #
# Pass C — host verify + itemize (deterministic; no LLM)
# --------------------------------------------------------------------------- #
def grade_checkpoint(book, p, state):
    """PROVENANCE: every trait/relationship evidence quote must resolve INSIDE book[0:p].
    Found in prefix -> grounded (causal). Found only in book[p:] -> LEAK (future evidence,
    i.e. the model used knowledge it shouldn't have). Not found -> unverified."""
    prefix = book[:p]
    grounded = leaked = unverified = 0
    evidences = ([t.get("evidence") for t in state.get("traits_so_far", [])] +
                 [r.get("evidence") for r in state.get("relationships_so_far", [])])
    for q in evidences:
        if not q:
            continue
        vp = verify_quote(prefix, q)
        if vp and tier_of(vp) in ("FULL", "PARTIAL"):
            grounded += 1
            continue
        # A leak is a quote that resolves FIRMLY and only AFTER p. A weak (THIN) match anywhere is
        # just an unverifiable paraphrase: counting it as a leak failed all 8 checkpoints of one
        # character (Kitty, A Servant of Reality) whose only "leak" matched THIN at 139k, before
        # the fork at 148k, and was carried forward by the fold.
        va = verify_quote(book[p:], q)
        if va and tier_of(va) in ("FULL", "PARTIAL"):
            leaked += 1
        else:
            unverified += 1
    n = grounded + leaked + unverified
    return {"claims": n, "grounded": grounded, "leaked": leaked, "unverified": unverified,
            "leak_free": leaked == 0}

def profile_richness(book, p, state):
    est = sum(1 for t in state.get("traits_so_far", []) if t.get("status") == "established")
    return {"n_traits": len(state.get("traits_so_far", [])), "n_established": est,
            "arc_fraction": round(p / max(1, len(book)), 3)}

def _overlap(a, b):
    """Jaccard word overlap of two strings (lowercased word-sets)."""
    wa, wb = set(re.findall(r"\w+", (a or "").lower())), set(re.findall(r"\w+", (b or "").lower()))
    return len(wa & wb) / len(wa | wb) if (wa or wb) else 0.0

def _dupe_prompt(gold, cands):
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(cands))
    return (
        f"ACTION TAKEN by the character:\n{gold}\n\nCANDIDATE ALTERNATIVES:\n{numbered}\n\n"
        "Which candidates describe THE SAME choice as the ACTION TAKEN (a paraphrase, a restatement, "
        "or the same decision at different wording/detail), rather than a genuinely different road "
        "NOT taken? Judge the underlying choice, not the phrasing.\n"
        'Return ONLY JSON {"same": [indices]} (empty list if all are genuinely different).'
    )

def _norm_prompt(options):
    numbered = "\n".join(f"{i}. {o}" for i, o in enumerate(options))
    return (
        "Rewrite each candidate action below into ONE UNIFORM style, so that no candidate can be "
        "singled out by its wording:\n"
        "  - begin with a bare verb phrase (\"Refuse the proposal and ...\"); NEVER start with a "
        "character name or a pronoun, and never name the actor\n"
        "  - 10-20 words each, comparable specificity, concreteness and confidence\n"
        "  - preserve each candidate's MEANING exactly; do not merge, drop, judge or reorder them\n"
        f"CANDIDATES:\n{numbered}\n\n"
        f'Return ONLY JSON {{"rewritten": [str]}} with exactly {len(options)} strings, SAME order.'
    )

_PRONOUN_RE = re.compile(r"^(she|he|they|her|his|their)\b")

def surface_audit(character, aliases, gold, distractors):
    """Host-side guard against the eval's worst failure mode: the gold being identifiable by a
    surface feature instead of by persona reasoning. (The v1 corpus was 100% gold-starts-with-the-
    character's-name vs 4% of distractors — a shortcut that scores ~1.0 with no profile at all.)"""
    names = [character.split()[0].lower()] + [str(a).lower() for a in (aliases or [])]
    def marked(s):
        t = (s or "").strip().lower()
        return any(t.startswith(n) for n in names if n) or bool(_PRONOUN_RE.match(t))
    lens = [len((o or "").split()) for o in [gold] + list(distractors)]
    named_gold = marked(gold) and not any(marked(d) for d in distractors)
    len_outlier = bool(distractors) and (lens[0] in (max(lens), min(lens))) and (max(lens) - min(lens)) > 8
    return {"gold_uniquely_named": named_gold, "gold_length_outlier": len_outlier,
            "word_counts": lens, "surface_ok": not (named_gold or len_outlier)}

def build_item(book, character, aliases, offset, state, beat, client=None, model=None, usage=None):
    """One contrastive eval item: context-so-far (input) + gold action (held out) + distractors.

    Distractors are THIS beat's own alternatives — the roads-not-taken at the SAME fork — so a
    model must reason about the persona, not exploit a wrong-scene giveaway (cross-beat actions
    were trivially rejectable). Three defenses, since a contrastive item is only as good as its
    option set:

      1. gold-restatement — lexical prefilter, then a SEMANTIC dedup call (paraphrases like
         "walk three miles to Netherfield" vs the gold "decides to ... walk the three miles to
         Netherfield on foot" sail past word overlap, and make the item unanswerable).
      2. surface tell — every option is rewritten into one uniform style by a BLIND call: options
         are shuffled and unlabeled, so the rewriter cannot mark the gold even if it recognises it.
      3. host verification — `surface_audit` re-checks the result and `weak`/`surface_ok` gate the
         item downstream. Constrain the model, verify host-side.

    Without client/model the LLM defenses are skipped (lexical prefilter only) and the item is
    flagged `options_normalized: False`."""
    gold = beat.get("action", "")
    pool, seen = [], {gold.strip().lower()}
    for cand in (beat.get("alternatives") or []):
        k = (cand or "").strip().lower()
        if k and k not in seen and _overlap(cand, gold) < 0.5:   # cheap prefilter; semantics below
            seen.add(k); pool.append(cand)

    normalized = False
    if client and pool:
        # 1. semantic dedup — drop alternatives that are the gold restated
        d = llm_json(client, model, _dupe_prompt(gold, pool), usage=usage) or {}
        same = {i for i in (d.get("same") or []) if isinstance(i, int) and 0 <= i < len(pool)}
        pool = [c for i, c in enumerate(pool) if i not in same]

        # 2. blind uniform restyle of [gold] + pool (shuffled so the rewriter cannot mark the gold)
        if pool:
            opts = [gold] + pool
            order = list(range(len(opts)))
            random.Random(f"{character}:{offset}").shuffle(order)
            r = llm_json(client, model, _norm_prompt([opts[i] for i in order]), usage=usage) or {}
            rw = r.get("rewritten")
            if isinstance(rw, list) and len(rw) == len(opts) and all(isinstance(x, str) and x.strip() for x in rw):
                back = [None] * len(opts)
                for pos, oi in enumerate(order):
                    back[oi] = rw[pos].strip()
                # a restyle that collapses two options into one would silently create a second
                # correct answer — keep the rewrite only if every option stays distinct
                if len({b.lower() for b in back}) == len(back):
                    gold, pool, normalized = back[0], back[1:], True

    v = verify_quote(book, beat.get("action_quote", ""))
    return {
        "context_so_far": {
            "backstory_so_far": state.get("backstory_so_far", ""),
            "traits_so_far": [{"trait": t.get("trait"), "status": t.get("status")}
                              for t in state.get("traits_so_far", [])],
            "relationships_so_far": [{"who": r.get("who"), "stance_now": r.get("stance_now")}
                                     for r in state.get("relationships_so_far", [])],
            "mood_now": state.get("mood_now", ""),
            "moment": beat.get("moment", ""),
            "observation": beat.get("observation", ""),
            # NB: no `alternatives` here — the roads-not-taken ARE the distractors, so listing them
            # in the context would hand the model the answer set. Kept under `beat` for provenance.
        },
        "gold_action": gold,
        "gold_action_raw": beat.get("action", ""),
        "gold_action_quote": beat.get("action_quote", ""),
        "gold_quote_grounded": bool(v and tier_of(v) in ("FULL", "PARTIAL")),
        "distractors": pool,
        "n_distractors": len(pool),
        "options_normalized": normalized,
        "surface": surface_audit(character, aliases, gold, pool),
        "weak": len(pool) < 2,                       # <2 same-fork distractors => too easy
        "profile_richness": profile_richness(book, offset, state),
    }

# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def anchor_windows(client, model, book, character, aliases, is_narrator, steps, anchors, usage,
                   reuse=None):
    """`reuse` = [{offset, ...}] from a previous run: skips fork DISCOVERY (the expensive map-reduce
    scan over the whole book) while still re-deriving windows, so a fold-margin change can be
    rebuilt for ~40% of the original cost against identical anchors."""
    if reuse:
        offsets = [r["offset"] for r in reuse]
        return offsets, [book[max(0, o - 1200): o + 2600] for o in offsets], reuse
    return _anchor_windows_discover(client, model, book, character, aliases, is_narrator,
                                    steps, anchors, usage)


def _anchor_windows_discover(client, model, book, character, aliases, is_narrator, steps, anchors,
                             usage):
    """Return (offsets, windows, forks). anchors='fork' locates the character's high-stakes
    BRANCH POINTS (validated to beat even-sampling on realistic novels: 8/8 canonical forks on
    Pride & Prejudice / Jane Eyre / Little Women); 'even' is the legacy uniform sampler."""
    if anchors == "fork":
        forks = find_forks(client, model, book, character, aliases, k=steps,
                           llm_json=llm_json, usage=usage)
        offsets = [f["offset"] for f in forks]
        windows = [book[max(0, o - 1200): o + 2600] for o in offsets]
        return offsets, windows, forks
    windows, offsets = build_windows(book, character, aliases, is_narrator, steps)
    return offsets, windows, [None] * len(offsets)

def walk_character(client, model, book, character, aliases, is_narrator, steps, workers,
                   anchors="fork", reuse=None, fold_margin=FOLD_MARGIN, fold_cut="scene",
                   fork_fn=None, fold_fn=None):
    """fork_fn(book, character, aliases, k) -> forks and fold_fn(book, character, aliases,
    offsets) -> states replace the two long-text steps (used by trajectory_rlm); everything
    else, including the decision extraction and item building, is shared."""
    usage = _new_usage()
    if fork_fn and not reuse:
        forks = fork_fn(book, character, aliases, steps)
        offsets = [f["offset"] for f in forks]
        windows = [book[max(0, o - 1200): o + 2600] for o in offsets]
    else:
        offsets, windows, forks = anchor_windows(client, model, book, character, aliases,
                                                 is_narrator, steps, anchors, usage, reuse=reuse)
    if fold_fn:
        states = fold_fn(book, character, aliases, offsets)
    else:
        states = fold(client, model, book, character, aliases, offsets, usage=usage,
                      margin=fold_margin, cut=fold_cut)                                     # Pass A
    prior_states = [dict(_EMPTY_STATE)] + states[:-1]                                        # C_{i-1}
    beats = extract_beats(client, model, character, aliases, windows, prior_states,
                          workers, usage=usage)                                             # Pass B
    # Pass C — itemize only ACTOR beats with a real action
    actor = [(i, b) for i, b in enumerate(beats)
             if b.get("target_is_actor") and b.get("action")]

    # itemization now makes LLM calls (dedup + blind restyle), so run the beats in parallel and
    # merge each worker's usage single-threaded, as in Pass B
    def item_of(ib):
        i, b = ib
        u = _new_usage()
        it = build_item(book, character, aliases, offsets[i], states[i], b,
                        client=client, model=model, usage=u)
        return i, it, u
    items = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, it, u in ex.map(item_of, actor):
            items[i] = it
            for k in _USAGE_KEYS:
                usage[k] += u[k]
            usage["calls"] += u["calls"]

    traj = []
    for i, b in actor:
        st = states[i]
        rec = {
            "window_index": i, "offset": offsets[i],
            "checkpoint": st,
            "checkpoint_grounding": grade_checkpoint(book, offsets[i], st),
            "beat": {k: b.get(k) for k in ("moment", "observation", "alternatives", "action",
                                           "action_quote", "why", "mood", "consequence", "reveals",
                                           "situation_from_prefix_chars")},
            "eval_item": items[i],
        }
        if forks[i]:                                    # fork metadata (stakes + detected desc)
            rec["fork"] = {"stakes": forks[i]["stakes"], "desc": forks[i]["desc"]}
        traj.append(rec)
    return traj, len(windows), usage

def state_path(book, model, tag=""):
    bslug = re.sub(r"\W+", "_", os.path.basename(book).rsplit(".", 1)[0]).strip("_")
    mslug = re.sub(r"\W+", "_", model).strip("_")
    suffix = f"_{tag}" if tag else ""
    return f"benchmark_results/trajectory_{bslug}__{mslug}{suffix}.json"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--model", default="google/gemini-4-argon")
    ap.add_argument("--max-characters", type=int, default=1)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=32, help="parallel window extractions (Pass B)")
    ap.add_argument("--anchors", choices=["fork", "even"], default="fork",
                    help="fork = locate high-stakes BRANCH POINTS (recommended; beats even-sampling "
                         "on realistic novels); even = legacy uniform arc sampling.")
    ap.add_argument("--no-strip", action="store_true")
    ap.add_argument("--fold-margin", type=int, default=FOLD_MARGIN,
                    help="chars before each fork the Pass-A fold must not read (see FOLD_MARGIN)")
    ap.add_argument("--fold-cut", choices=["scene", "margin"], default="scene",
                    help="scene = stop the fold at the last scene break >= fold-margin before the "
                         "fork (default, see SCENE_RE); margin = the v2 fixed-margin cut")
    ap.add_argument("--reuse-anchors", default="",
                    help="path to a previous trajectory file for this book: reuse its cast and "
                         "fork offsets, skipping discovery + the fork scan")
    ap.add_argument("--tag", default="v3",
                    help="filename suffix, e.g. --tag v2, so a rebuild never clobbers a prior corpus")
    args = ap.parse_args()

    book = load_book(args.book, strip=not args.no_strip)
    sha = book_sha(book)
    prior = json.load(open(args.reuse_anchors)) if args.reuse_anchors else None
    print(f"book: {args.book} | {len(book)} chars (~{len(book)//4} tok) | sha={sha}")
    client = _client()

    if prior:
        cast = {"narration": prior.get("narration"), "protagonist": prior.get("protagonist"),
                "characters": [{"name": nm, "aliases": c.get("aliases", []),
                                "is_narrator": c.get("is_narrator", False),
                                "role": c.get("role", "?")}
                               for nm, c in prior.get("characters", {}).items()]}
        print(f"Phase 0: reusing cast + anchors from {os.path.basename(args.reuse_anchors)}")
    else:
        from persona_bench.extract import discover
        print("Phase 0: discovering cast …")
        cast = discover(book, args.model)
    if not cast or not cast.get("characters"):
        raise SystemExit("Cast discovery failed. Check the book and model response.")
    print(f"  narration={cast['narration']} protagonist={cast['protagonist']} "
          f"({len(cast['characters'])} chars)")

    out = {"book": args.book, "book_sha": sha, "model": args.model,
           "params": {"steps": args.steps, "anchors": args.anchors,
                      "fold_margin": args.fold_margin, "fold_cut": args.fold_cut,
                      "reused_anchors_from": os.path.basename(args.reuse_anchors) or None},
           "narration": cast["narration"],
           "protagonist": cast["protagonist"], "usage": _new_usage(), "characters": {}}
    os.makedirs("benchmark_results", exist_ok=True)
    path = state_path(args.book, args.model, args.tag)

    for c in cast["characters"][:args.max_characters]:
        nm, al, is_narr = c["name"], c.get("aliases", []), c.get("is_narrator", False)
        print(f"\n{nm} (narrator={is_narr}, {c.get('role','?')}) — folding + extracting …")
        reuse = None
        if prior:
            reuse = [{"offset": t["offset"], **(t.get("fork") or {})}
                     for t in prior["characters"].get(nm, {}).get("trajectory", [])]
            if not reuse:
                print(f"  (no prior anchors for {nm} — skipping)"); continue
        traj, nwin, usage = walk_character(client, args.model, book, nm, al, is_narr,
                                           args.steps, args.workers, anchors=args.anchors,
                                           reuse=reuse, fold_margin=args.fold_margin,
                                           fold_cut=args.fold_cut)
        for k in list(out["usage"]):                       # roll character usage into the run total
            out["usage"][k] += usage[k]
        lf = sum(t["checkpoint_grounding"]["leak_free"] for t in traj)
        gq = sum(t["eval_item"]["gold_quote_grounded"] for t in traj)
        so = sum(t["eval_item"]["surface"]["surface_ok"] for t in traj)
        us = sum(1 for t in traj if t["eval_item"]["surface"]["surface_ok"]
                 and not t["eval_item"]["weak"] and t["checkpoint_grounding"]["leak_free"])
        out["characters"][nm] = {"aliases": al, "is_narrator": is_narr,
                                 "role": c.get("role", "?"), "n_windows": nwin,
                                 "usage": usage, "trajectory": traj}
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  -> {len(traj)} beats | leak-free checkpoints {lf}/{len(traj)} | "
              f"gold-quote grounded {gq}/{len(traj)} | surface-ok {so}/{len(traj)} | "
              f"USABLE {us}/{len(traj)} | {usage['calls']} calls, {usage['total_tokens']} tok")

    u = out["usage"]
    print(f"\nusage: {u['calls']} calls | {u['prompt_tokens']} prompt + "
          f"{u['completion_tokens']} completion = {u['total_tokens']} tok")
    print(f"saved -> {path}")

if __name__ == "__main__":
    main()
