"""Discover and validate characters before extracting their decisions."""

import json
import os
import re

from persona_bench.book_utils import candidate_names, occ


def book_sample(book, n_excerpts=6, opening=5000, exlen=1500):
    """Bounded sample (~14k chars) so discovery never blows the prompt cap: the opening
    (reveals narration/POV) + evenly-spaced excerpts. Candidate names already encode
    frequency; occurrence is validated host-side, so the full book isn't needed here."""
    parts = [book[:opening]]
    step = max(1, len(book) // (n_excerpts + 1))
    for i in range(1, n_excerpts + 1):
        p = i * step
        parts.append(book[p : p + exlen])
    return "\n\n[...]\n\n".join(parts)


def discover(book, model):
    """Phase 0 as a DIRECT structured call (NOT the agentic RLM loop): discovery is one-shot
    judgment over a bounded sample + candidate names, so it needs no code-REPL/exploration —
    and the agentic loop runs away (OpenRouter reports cost=0, so fast-rlm's money cap never
    fires; the agent loops until the hard 200k token cap). A single bounded call is robust."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ.get("API_KEY", ""),
        base_url=os.environ.get("API_BASE", "https://openrouter.ai/api/v1"),
    )
    cands = candidate_names(book)
    prompt = (
        "Identify the CAST of this novel from the SAMPLES (opening + passages across the book) "
        "and CANDIDATE names (most frequent capitalized tokens that ACTUALLY occur, with counts).\n"
        "Judge from the samples + counts, NOT prior knowledge: the OPENING reveals narration mode; "
        "a FIRST-PERSON narrator (writes as 'I') is named rarely yet may be the protagonist "
        "(low count, high centrality); EXCLUDE places/orgs from candidates; CLUSTER names/handles "
        "for one person as aliases; use only names that occur in the text.\n\n"
        'Return ONLY JSON: {"narration": str, "protagonist": str, "characters": '
        '[{"name": str, "aliases": [str], "is_narrator": bool, "role": str, '
        '"centrality": int(1-10), "note": str}]}\n\n'
        f"CANDIDATES: {json.dumps(cands)}\n\nSAMPLES:\n{book_sample(book)}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=16000,
    )  # generous: gemini reasoning tokens eat the budget
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        cast = json.loads(m.group(0)) if m else None
    except Exception as ex:
        print(
            f"  discovery parse failed ({ex}); finish={resp.choices[0].finish_reason}, "
            f"len(content)={len(text)}"
        )
        cast = None
    # validation: drop hallucinated characters (name+aliases occur < 3x)
    kept = []
    for c in (cast or {}).get("characters", []):
        if occ(book, [c.get("name")] + (c.get("aliases") or [])) >= 3:
            kept.append(c)
    if cast:
        cast["characters"] = sorted(kept, key=lambda c: -c.get("centrality", 0))
    return cast
