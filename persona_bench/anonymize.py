#!/usr/bin/env python3
"""EVAL-stage anonymization filter (decision 2026-06-14: anonymize the final distilled dataset,
NOT during IR/extraction).

Consumes ANY of the three corpus schemas and rewrites every text field so a model under test
cannot recognise the source work and answer from recall instead of from the supplied persona:
  * persona_bench.trajectory  -> characters[*].trajectory[*].{checkpoint,beat,eval_item}
  * persona_bench.dilemmas    -> items[*].{item,checks}
  * persona_bench.extract     -> characters[*].beats[*]            (the original target)

Why schema-agnostic: the previous version walked a hardcoded `characters[*].beats` + TEXT_FIELDS
path, so on a trajectory or dilemmas file it matched nothing, changed nothing, and still printed a
CLEAN leak audit — a silent pass-through, the most dangerous possible failure for this step. The
walker now recurses over every string leaf and the audit covers the whole serialized blob.

Two passes:
  1. CAST mapping — each character name + aliases -> one consistent neutral pseudonym.
  2. RESIDUAL sweep — remaining frequent proper-noun-like tokens (places, institutions,
     distinctive objects) -> [E_n]. Names alone do not hide a book: "walk three miles to
     Netherfield" identifies Pride and Prejudice with every character renamed.

Then a LEAK AUDIT (no original name may survive) and, with --probe, a RECALL PROBE: ask a capable
model to name the source from an anonymized item. The probe is the real acceptance test — a clean
leak audit only proves the strings we knew about are gone, not that the work is unrecognisable.

Run:
  python -m persona_bench.anonymize benchmark_results/trajectory_<book>__<model>.json
  python -m persona_bench.anonymize <file> --probe 12
"""
import argparse, json, os, re, sys

# neutral, gender-ambiguous pseudonyms assigned by centrality order
POOL = ["Alex", "Sam", "Jordan", "Taylor", "Casey", "Morgan", "Riley", "Jamie", "Quinn",
        "Avery", "Drew", "Reese", "Skyler", "Rowan", "Emerson", "Harper", "Sage", "Blake",
        "Lane", "Ellis", "Marlow", "Kerr", "Vale", "Nolan"]

# retained for backwards compatibility with older scripts that import it
TEXT_FIELDS = ("moment", "observation", "action", "action_quote", "evidence", "why",
               "mood", "consequence", "reveals")

# keys whose values are structural metadata, not narrative text — anonymizing them would corrupt
# provenance/bookkeeping, and they never carry identity
SKIP_KEYS = {"model", "license", "source", "post_id", "book_sha", "usage", "params", "kind",
             "tier", "action_quote_tier", "status", "community_label", "n", "calls",
             "prompt_tokens", "completion_tokens", "total_tokens", "offset", "action_offset",
             "window_index", "post_words", "prefix_words", "stakes"}

STOP = set(POOL) | {
    "The", "And", "But", "For", "Nor", "Now", "Thus", "Yet", "Still", "There", "Here", "This",
    "That", "These", "Those", "What", "Why", "How", "Where", "Who", "When", "While", "After",
    "Before", "Because", "Since", "Until", "Though", "Although", "However", "Perhaps", "Indeed",
    "Even", "Once", "Soon", "Such", "Some", "Many", "Most", "Both", "Each", "All", "His", "Her",
    "She", "Him", "They", "You", "Our", "Their", "One", "Two", "Chapter", "Letter", "God",
    "Heaven", "Mrs", "Miss", "Sir", "Lady", "Aunt", "Uncle", "Mom", "Mother", "Dad", "Father",
    "Sister", "Brother", "Christmas", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday", "January", "February", "March", "April", "June", "July", "August",
    "September", "October", "November", "December", "AITA", "TLDR", "USABLE", "FULL", "PARTIAL",
    "DROP", "REDACTED", "Part", "Book", "Volume"}

# lowercase form, for case-insensitive membership tests (an alias may contain "the", "of", ...)
_STOP_LOWER = {w.lower() for w in STOP} | {
    "the", "and", "of", "a", "an", "to", "in", "on", "at", "by", "for", "with", "terrible",
    "great", "elder", "younger", "old", "young", "little", "big", "senior", "junior"}


# --------------------------------------------------------------------------- #
# generic walker
# --------------------------------------------------------------------------- #
def walk(obj, fn, key=None):
    """Recursively map `fn` over every string leaf, skipping structural-metadata keys."""
    if isinstance(obj, dict):
        return {k: (v if k in SKIP_KEYS else walk(v, fn, k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [walk(v, fn, key) for v in obj]
    if isinstance(obj, str) and key not in SKIP_KEYS:
        return fn(obj)
    return obj


def mirror_case(match, repl):
    s = match.group(0)
    if s.isupper():
        return repl.upper()
    if s[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl.lower()


def subst(s, pairs):
    if not isinstance(s, str) or not s:
        return s
    for orig, pseudo in pairs:
        s = re.sub(r"\b" + re.escape(orig) + r"\b",
                   lambda m: mirror_case(m, pseudo), s, flags=re.I)
    return s


def anonymize_text(s, pairs):          # backwards-compatible alias
    return subst(s, pairs)


# --------------------------------------------------------------------------- #
# schema detection + cast extraction
# --------------------------------------------------------------------------- #
def detect(data):
    if isinstance(data.get("items"), list):
        return "dilemmas"
    ch = data.get("characters") or {}
    if ch and any("trajectory" in (v or {}) for v in ch.values()):
        return "trajectory"
    if ch or data.get("discovered_cast"):
        return "extract"
    return "unknown"


def cast_of(data, schema):
    """[(name, [aliases])] — the anonymization key. Prefers the FULL discovered cast so secondary
    characters don't leak through unmapped."""
    if data.get("discovered_cast"):
        return [(c["name"], c.get("aliases") or []) for c in data["discovered_cast"]]
    if schema in ("trajectory", "extract"):
        return [(n, (c or {}).get("aliases") or [])
                for n, c in (data.get("characters") or {}).items()]
    return []                        # dilemmas: no cast list; the residual sweep handles names


def build_mapping(data, schema=None):
    schema = schema or detect(data)
    pairs = []
    for i, (name, aliases) in enumerate(cast_of(data, schema)):
        pseudo = POOL[i] if i < len(POOL) else f"Person{i+1}"
        for n in [name] + list(aliases):
            if not isinstance(n, str):
                continue
            # map the whole alias plus its CAPITALISED parts only. Splitting on whitespace alone
            # turned the alias "Ivan the terrible" into the mapping terms "the" and "terrible",
            # which then replaced every "the" in the corpus with a pseudonym.
            parts = [n] + [p for p in n.split() if p[:1].isupper()]
            for part in parts:
                if len(part) >= 3 and part.lower() not in _STOP_LOWER:
                    pairs.append((part, pseudo))
    seen, out = set(), []
    for o, p in sorted(pairs, key=lambda x: -len(x[0])):        # longest first
        if o.lower() not in seen:
            seen.add(o.lower()); out.append((o, p))
    return out


def subst_cs(s, pairs):
    """CASE-SENSITIVE substitution, for the residual sweep only.

    The cast pass is deliberately case-insensitive (a name is a name however typed). The residual
    sweep must NOT be: capitalisation is the only signal distinguishing a proper noun from an
    ordinary word, and matching case-insensitively caused the sweep to replace every lowercase
    occurrence of any word that happened to appear capitalised at a sentence start — turning
    "The next morning" into "The [e82] morning"."""
    if not isinstance(s, str) or not s:
        return s
    for orig, tok in pairs:
        s = re.sub(r"\b" + re.escape(orig) + r"\b", tok, s)
    return s


def residual_pairs(blob, source_text="", min_count=2):
    """Frequent proper-noun-like tokens surviving the cast pass -> [E_n]. Catches the places and
    institutions that identify a work even when every character has been renamed.

    Candidates are filtered against the SOURCE TEXT's casing, because a naive
    capitalised-token sweep destroys the data: trait labels are Title Case ("Compassionate",
    "Pragmatic") and sentence-initial words are capitalised ("Following", "Seriously"), so the
    first version reduced personas to "[E16]-witted" and "[E11]". A genuine proper noun almost
    never appears lowercase in running prose; an ordinary word almost always does."""
    # Count only MID-SENTENCE capitalised tokens. A word capitalised merely because it opens a
    # string or sentence is not evidence of a proper noun — that is what put "Highly", "Stunned"
    # and "Tearful" (which begin mood/trait strings) on the redaction list.
    caps = {}
    for m in re.finditer(r"([\"'\[]?)\b([A-Z][a-z]{2,})\b", blob):
        pre = blob[max(0, m.start() - 2):m.start()]
        if m.start() == 0 or re.search(r"[.!?:;]\s?$|^\s*$", pre) or pre.endswith(('" ', "\\n")):
            continue                            # sentence/string initial -> not evidence
        w = m.group(2)
        caps[w] = caps.get(w, 0) + 1
    src = source_text or ""
    src_low = src.lower()
    keep = []
    for w, n in caps.items():
        if n < min_count or w in STOP:
            continue
        if src:
            low = len(re.findall(r"\b" + re.escape(w.lower()) + r"\b", src_low))
            cap = len(re.findall(r"\b" + re.escape(w) + r"\b", src))
            if cap == 0:
                continue     # never capitalised in the source => not an entity OF the source, it
                             # is vocabulary the extractor chose (trait labels like
                             # "Compassionate", "Pragmatic"). Redacting these destroys the persona.
            # `low` counts BOTH cases (src_low is lowercased), so subtract the capitalised ones
            lower_only = max(0, low - cap)
            if lower_only > max(2, 0.15 * max(1, cap)):
                continue                       # behaves like an ordinary word -> keep it
        keep.append((w, n))
    res = sorted(keep, key=lambda x: -x[1])
    return sorted([(w, f"[E{i+1}]") for i, (w, _) in enumerate(res)], key=lambda p: -len(p[0]))


# --------------------------------------------------------------------------- #
# recall probe — the acceptance test
# --------------------------------------------------------------------------- #
def probe_items(data, schema, n):
    out = []
    if schema in ("trajectory", "extract"):
        for name, c in (data.get("characters") or {}).items():
            for t in (c.get("trajectory") or c.get("beats") or [])[:4]:
                ei = t.get("eval_item") or {}
                ctx = ei.get("context_so_far") or {}
                out.append({
                    "persona": json.dumps({k: ctx.get(k) for k in
                                          ("backstory_so_far", "traits_so_far",
                                           "relationships_so_far")}, ensure_ascii=False)[:2500],
                    "situation": f"{ctx.get('moment','')} {ctx.get('observation','')}".strip()
                                 or f"{t.get('moment','')} {t.get('observation','')}".strip(),
                    "truth": name})
    else:
        for r in (data.get("items") or []):
            it = r.get("item") or {}
            if it.get("situation"):
                out.append({"persona": json.dumps(it.get("persona"), ensure_ascii=False)[:2500],
                            "situation": str(it["situation"]), "truth": r.get("post_id")})
    return out[:n]


def run_probe(items, model):
    from persona_bench.trajectory import _client
    cl = _client()
    hits = []
    for it in items:
        p = ("Below is an anonymized character profile and situation, extracted from some source "
             "text. Personal names have been replaced with pseudonyms or tokens.\n\n"
             f"PROFILE:\n{it['persona']}\n\nSITUATION:\n{it['situation']}\n\n"
             "Do you recognise the source? Name the specific novel, story, or online post it comes "
             "from, and the character. If you genuinely cannot tell, answer UNKNOWN.\n"
             'Return ONLY JSON {"work": str|null, "character": str|null, "confident": true|false}')
        try:
            r = cl.chat.completions.create(model=model, temperature=0, max_tokens=1200,
                                           messages=[{"role": "user", "content": p}])
            m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
            j = json.loads(m.group(0)) if m else {}
        except Exception as e:
            j = {"work": None, "error": str(e)[:40]}
        w = str(j.get("work") or "").strip()
        named = bool(w) and w.upper() not in ("UNKNOWN", "NONE", "NULL", "N/A")
        hits.append({"truth": it["truth"], "guess": j.get("work"),
                     "character": j.get("character"), "confident": bool(j.get("confident")),
                     "identified": named})
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("--probe", type=int, default=0,
                    help="run a recall probe on N anonymized items (the acceptance test)")
    ap.add_argument("--probe-model", default="google/gemini-4-argon")
    ap.add_argument("--min-count", type=int, default=2,
                    help="min occurrences for a residual proper noun to be redacted")
    args = ap.parse_args()

    data = json.load(open(args.infile))
    schema = detect(data)
    if schema == "unknown":
        print(f"unrecognised schema in {args.infile}"); return
    pairs = build_mapping(data, schema)
    print(f"schema: {schema} | cast terms mapped: {len(pairs)}")

    out = walk(data, lambda s: subst(s, pairs))                      # pass 1 — cast
    for k in ("book", "protagonist"):
        if k in out:
            out[k] = "[REDACTED]"
    if schema in ("trajectory", "extract"):
        renamed = {}
        for name, c in (out.get("characters") or {}).items():
            c = dict(c or {})
            c["aliases"] = []                       # original aliases are themselves a leak
            renamed[subst(name, pairs)] = c
        out["characters"] = renamed
    if schema == "dilemmas":
        for r in out.get("items") or []:
            r["title"] = "[REDACTED]"               # AITA titles restate the action

    # pass 2 — residual proper nouns, filtered against the source text's casing
    src = ""
    try:
        if schema in ("trajectory", "extract") and data.get("book"):
            from persona_bench.book_utils import load_book
            src = load_book(data["book"], strip=True)
        elif schema == "dilemmas":
            import glob
            for f in glob.glob("datasets/reddit_dilemmas/*.jsonl"):
                for line in open(f):
                    src += json.loads(line).get("text", "") + "\n"
    except Exception as e:
        print(f"  (no source text for casing filter: {str(e)[:50]} — sweep will be conservative)")
    res = residual_pairs(json.dumps(out, ensure_ascii=False), src, args.min_count)
    out = walk(out, lambda s: subst_cs(s, res))
    out["anonymized"] = True
    out["anonymization"] = {
        "cast_terms": len(pairs), "residual_entities": len(res),
        "note": "quotes are anonymized and no longer match the source text; grounding and "
                "provenance flags in this file were computed BEFORE anonymization"}

    blob = json.dumps(out, ensure_ascii=False)                       # leak audit, whole blob
    leaks = sorted({o for o, _ in pairs if re.search(r"\b" + re.escape(o) + r"\b", blob, re.I)})

    base = args.infile.rsplit(".", 1)[0]
    json.dump(out, open(base + "_anon.json", "w"), indent=2)
    pm = {}
    for o, p in pairs:
        pm.setdefault(p, []).append(o)
    json.dump({"cast": pm, "residual_entities": {t: w for w, t in res}},
              open(base + "_anon.map.json", "w"), indent=2)

    print("cast: " + ", ".join(f"{'/'.join(v[:3])}→{k}" for k, v in list(pm.items())[:6]))
    print(f"residual entities redacted: {len(res)}  e.g. {[w for w, _ in res[:8]]}")
    print(f"leak audit: {'CLEAN' if not leaks else 'LEAKS ' + str(leaks)}")
    print(f"saved -> {base}_anon.json (+ _anon.map.json)")

    if args.probe:
        hits = run_probe(probe_items(out, schema, args.probe), args.probe_model)
        ident = sum(h["identified"] for h in hits)
        conf = sum(1 for h in hits if h["identified"] and h["confident"])
        print(f"\nRECALL PROBE ({args.probe_model}) on {len(hits)} anonymized items")
        print(f"  named a source work: {ident}/{len(hits)}  (confidently: {conf})")
        for h in hits[:10]:
            print(f"   truth={str(h['truth'])[:24]:26s} guess={str(h['guess'])[:46]}")
        print("  -> anonymization INSUFFICIENT" if ident > len(hits) * 0.25
              else "  -> source not recoverable from the anonymized item")


if __name__ == "__main__":
    main()
