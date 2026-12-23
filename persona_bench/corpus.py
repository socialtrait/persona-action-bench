"""Load extracted decisions and format persona prompts."""

import glob, json, os, re


def _persona_novel(ctx, mood=False):
    traits = (
        "; ".join(f"{t.get('trait')}" for t in (ctx.get("traits_so_far") or []))
        or "(none yet)"
    )
    rels = (
        "; ".join(
            f"{r.get('who')}: {r.get('stance_now')}"
            for r in (ctx.get("relationships_so_far") or [])
        )
        or "(none yet)"
    )
    return (
        f"WHO YOU ARE (as your life has gone so far):\n{ctx.get('backstory_so_far', '')}\n\n"
        f"YOUR CHARACTER: {traits}\n"
        f"PEOPLE IN YOUR LIFE: {rels}\n"
        + (f"HOW YOU FEEL RIGHT NOW: {ctx.get('mood_now', '')}\n" if mood else "")
    )


def _persona_reddit(p, mood=False):
    rels = (
        "; ".join(
            f"{r.get('who')} ({r.get('relation')}): {r.get('stance')}"
            for r in (p.get("relationships") or [])
        )
        or "(none stated)"
    )
    vals = (
        "; ".join(
            (v.get("value") if isinstance(v, dict) else str(v))
            for v in (p.get("values") or [])
        )
        or "(not stated)"
    )
    som = p.get("state_of_mind")
    som = som.get("state") if isinstance(som, dict) else som
    return (
        f"WHO YOU ARE: {p.get('self_description') or '(not stated)'}\n"
        f"PEOPLE IN YOUR LIFE: {rels}\n"
        f"WHAT YOU CARE ABOUT: {vals}\n"
        f"HOW YOU TALK: {p.get('voice') or '(not stated)'}\n"
        + (f"HOW YOU FEEL RIGHT NOW: {som or '(not stated)'}\n" if mood else "")
    )


def load_corpus(anon=False, version="v3", mood=False):
    """Usable items from both sources.

    NOTE the novel gate deliberately ignores `surface` and `weak`: both are artifacts of the
    contrastive framing (is the gold pickable from a list?) and are meaningless for open-generation
    roleplay. Gating on them discarded ~34 otherwise-clean items, e.g. Yellowface 3/8.

    `version="v3"` (default) reads ONLY the `_v3` trajectory files: fold cut at the last scene
    break before each fork (trajectory.scene_cut), since v2's fixed 1,600-char margin still
    leaked (24/63 items solved from the profile alone, 2026-10-19). `version="v2"` reads the `_v2` files. The v1 fold read text up to the
    fork offset, so its checkpoints narrate the pending decision and 19/27 items were answerable
    from the profile with no situation shown -- see benchmark_results/DEPRECATED.md. Passing
    version="v1" is for reproducing those measurements, nothing else. A bare glob would silently
    load BOTH and duplicate every item."""
    items = []
    suffix = "_anon" if anon else ""
    for f in sorted(glob.glob(f"benchmark_results/trajectory_*{suffix}.json")):
        if ("_anon" in f) != anon:
            continue
        tag = re.search(r"_(v\d+|rlm)(?:_anon)?\.json$", f)
        if (tag.group(1) if tag else "v1") != version:
            continue
        d = json.load(open(f))
        work = os.path.basename(d.get("book") or f).rsplit(".", 1)[0]
        for name, c in (d.get("characters") or {}).items():
            for t in c.get("trajectory") or []:
                ei, g = t.get("eval_item") or {}, t.get("checkpoint_grounding") or {}
                ctx = ei.get("context_so_far") or {}
                gold = ei.get("gold_action_raw") or ei.get("gold_action")
                if not (g.get("leak_free") and ei.get("gold_quote_grounded") and gold):
                    continue
                items.append(
                    {
                        "src": "novel",
                        "work": work,
                        "subject": name,
                        "persona": _persona_novel(ctx, mood),
                        "situation": f"{ctx.get('moment', '')}\n{ctx.get('observation', '')}".strip(),
                        "gold": gold,
                        "stakes": (t.get("fork") or {}).get("stakes"),
                        # roads-not-taken: context, and the option space for oracle/ceiling probes
                        "alternatives": [
                            a
                            for a in ((t.get("beat") or {}).get("alternatives") or [])
                            if isinstance(a, str)
                        ],
                        # Pass-C output: semantically deduped against the gold + blind-restyled.
                        # Safe as a contrastive option set; raw `alternatives` are NOT (see choice_eval).
                        "distractors": [
                            a
                            for a in (ei.get("distractors") or [])
                            if isinstance(a, str)
                        ],
                        "richness": (ei.get("profile_richness") or {}).get(
                            "n_established"
                        ),
                    }
                )
    # Dilemmas runs are timestamped, so successive re-runs of the SAME posts each leave a file.
    # Use ONLY THE NEWEST file, not a merge. A newest-wins-per-post_id merge looks safer but is
    # not: a post that was usable under an OLD extraction and is filtered out by the current one
    # keeps its old persona, so a pipeline fix (e.g. PERSONA_MARGIN_WORDS) leaves stale leaky
    # personas in the corpus. Measured: after the margin fix the newest run had 45 usable items,
    # but the merge still returned 54 -- 9 of them pre-fix. Each run is a complete extraction of
    # the same post set, so the newest file is self-sufficient.
    seen = {}
    cands = [
        f
        for f in glob.glob(f"benchmark_results/dilemmas_*{suffix}.json")
        if ("_anon" in f) == anon
    ]
    for f in sorted(cands, key=os.path.getmtime)[-1:]:
        d = json.load(open(f))
        for r in d.get("items") or []:
            c, it = r.get("checks") or {}, r.get("item") or {}
            if not (c.get("usable") and it.get("situation") and it.get("action")):
                continue
            seen[r.get("post_id") or id(r)] = {
                "src": "reddit",
                "work": "r/AmItheAsshole",
                "subject": "the narrator",
                "persona": _persona_reddit(it.get("persona") or {}, mood),
                "situation": str(it["situation"]),
                "gold": str(it["action"]),
                "stakes": None,
                "alternatives": [
                    a for a in (it.get("alternatives") or []) if isinstance(a, str)
                ],
                "distractors": [],  # dilemmas have no Pass-C equivalent; choice_eval dedups
                "richness": (c.get("persona_provenance") or {}).get("grounded"),
            }
    items += list(seen.values())

    # novels: dedupe defensively on (work, subject, gold) in case a book was re-extracted
    uniq, out = set(), []
    for it in items:
        k = (it["src"], it["work"], it["subject"], (it["gold"] or "")[:120])
        if k not in uniq:
            uniq.add(k)
            out.append(it)
    return out
