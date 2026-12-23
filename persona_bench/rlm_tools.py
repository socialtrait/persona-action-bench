"""Self-contained document-navigation tools for fast-rlm agents.

Each function is passed to ``fast_rlm.run(..., tools=[...])``; fast-rlm extracts
the source via ``inspect.getsource`` and executes it inside the agent's Pyodide
REPL. So every tool MUST be self-contained: stdlib-only (``re``), import
internally, never close over module-level names, and return JSON-serializable
values. They all take the document ``text`` explicitly (the agent passes
``context["context"]``) and key results on character offsets so results compose:
``doc_outline`` -> ``doc_search`` -> ``doc_window`` all speak the same offsets.

Convention: call ``doc_outline`` FIRST to map the document, then drill in.
"""


def doc_outline(text):
    """Map the whole document in one call (CALL THIS FIRST).

    Example: doc_outline(context["context"]) ->
        {"n_chars": 408522,
         "segments": [{"header": "LETTER I.", "start": 1234, "end": 5678, "len": 4444}, ...],
         "top_names": [{"name": "Frankenstein", "count": 24}, ...]}

    segments = Letter/Chapter divisions (roman-numeral or arabic, case-insensitive,
    skips title-page/front-matter). top_names = most frequent Capitalized tokens,
    a cheap proxy for the main characters/places.
    """
    import re
    hdr = re.compile(r"(?im)^[ \t]*(letter|chapter|volume)\s+([ivxlcdm]+|\d+)\b[^\n]*")
    marks = [(m.start(), " ".join(m.group(0).split())) for m in hdr.finditer(text)]
    segments = []
    for i, (start, header) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        segments.append({"header": header, "start": start, "end": end, "len": end - start})
    # frequent capitalized tokens, minus common sentence-initial / stop words
    stop = {"The", "And", "But", "He", "She", "It", "I", "They", "We", "You",
            "His", "Her", "My", "Your", "Their", "This", "That", "These", "Those",
            "A", "An", "As", "At", "If", "In", "On", "Of", "To", "Yet", "So",
            "When", "Then", "Thus", "Now", "Nor", "For", "Be", "Do", "No", "Oh",
            "Chapter", "Letter", "Volume", "Mr", "Mrs", "Miss", "Saint", "St"}
    counts = {}
    for tok in re.findall(r"\b[A-Z][a-z]{2,}\b", text):
        if tok not in stop:
            counts[tok] = counts.get(tok, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:25]
    return {"n_chars": len(text),
            "segments": segments,
            "top_names": [{"name": n, "count": c} for n, c in top]}


def _rlm_register(spans):
    """Internal: record (start, end) spans a tool issued this run so citations
    can be validated/resolved host-side. Uses a REPL-global registry (persists
    across tool calls in the agent's session) and prints a parseable RLMCITE line
    to stdout (captured in the run log). Keeps the LARGEST end seen per start.
    """
    import json
    reg = globals().setdefault("_RLM_CITE_REGISTRY", {})
    for start, end in spans:
        if start not in reg or end > reg[start]:
            reg[start] = end
    print("RLMCITE " + json.dumps([[s, e] for s, e in spans]))


def doc_quote(text, substring):
    """Mint a citable `id` for a verbatim span YOU found in the document — e.g. a
    character's own first-person line you read via doc_window but that name-search
    (doc_mentions) never returned. Whitespace-tolerant (handles irregular spacing).

    Example: doc_quote(context["context"], 'I would like to speak to an attorney')
        -> {"id": 201993, "start": 201993, "end": 202034,
            "text": "I  would  like  to  speak  to  an  attorney"}
    Returns {"error": ...} if the text does not occur in the document. Use this to
    ground a character's OWN dialogue/action that gathering-by-name missed, then
    cite the returned `id`.
    """
    import re
    s = (substring or "").strip()
    if len(s) < 4:
        return {"error": "substring too short"}
    parts = re.split(r"\s+", s)
    pat = r"\s+".join(re.escape(p) for p in parts)
    m = re.search(pat, text) or re.search(pat, text, re.I)
    if not m:
        return {"error": "substring not found verbatim in document"}
    start, end = m.start(), m.end()
    _rlm_register([(start, end)])
    return {"id": start, "start": start, "end": end, "text": text[start:end]}


def doc_search(text, pattern, window=160, max_hits=50, whole_word=False):
    """Keyword-in-context search: every match of a regex with surrounding text.

    Example: doc_search(context["context"], "dreary night of November", window=200)
        -> [{"id": 90123, "start": 90123, "end": 90147, "before": "...",
             "match": "dreary night of November", "after": "...next 200 chars..."}]

    `id` (== start char offset) is the citable handle. `pattern` is a regex
    (case-insensitive); whole_word wraps it in \\b...\\b. To cite a full sentence
    as evidence, prefer doc_sentences/doc_mentions (they span a whole passage).
    """
    import re
    pat = r"\b(?:" + pattern + r")\b" if whole_word else pattern
    rx = re.compile(pat, re.I)
    out = []
    for m in rx.finditer(text):
        s = m.start()
        out.append({"id": s, "start": s, "end": m.end(),
                    "before": text[max(0, s - window): s],
                    "match": m.group(0),
                    "after": text[m.end(): m.end() + window]})
        if len(out) >= max_hits:
            break
    _rlm_register([(o["start"], o["end"]) for o in out])
    return out


def doc_sentences(text, pattern, max_hits=50):
    """Whole sentences containing a regex match (proper sentence boundaries).

    Example: doc_sentences(context["context"], "fiend")[0]
        -> {"id": 120, "start": 120, "end": 240, "text": "Full sentence ... fiend ..."}

    `id` (== start char offset) is the citable handle for evidence. Expands each
    match out to the surrounding sentence (bounded by . ! ?), de-duplicating
    overlaps. Offsets index the original text.
    """
    import re
    rx = re.compile(pattern, re.I)
    out, seen_end = [], -1
    for m in rx.finditer(text):
        ls = text.rfind(".", 0, m.start())
        for p in (text.rfind("!", 0, m.start()), text.rfind("?", 0, m.start())):
            ls = max(ls, p)
        start = ls + 1
        ne = len(text)
        for p in (text.find(".", m.end()), text.find("!", m.end()), text.find("?", m.end())):
            if p != -1:
                ne = min(ne, p)
        end = ne + 1
        if start <= seen_end:
            continue
        seen_end = end
        out.append({"id": start, "start": start, "end": end, "text": text[start:end].strip()})
        if len(out) >= max_hits:
            break
    _rlm_register([(o["start"], o["end"]) for o in out])
    return out


def doc_window(text, start, end):
    """Clean slice of the document, snapped outward to whitespace boundaries.

    Example: doc_window(context["context"], 90123, 90323)
        -> {"start": 90120, "end": 90330, "text": "...clean span, no mid-word cuts..."}

    Use after doc_search/doc_outline to pull an exact passage by offset without
    off-by-one mid-word cuts.
    """
    import re
    a, b = max(0, min(start, end)), min(len(text), max(start, end))
    while a > 0 and not text[a - 1].isspace():
        a -= 1
    while b < len(text) and not text[b].isspace():
        b += 1
    return {"start": a, "end": b, "text": text[a:b].strip()}


def doc_count(text, pattern, whole_word=True):
    """Exact count of regex matches (case-insensitive).

    Example: doc_count(context["context"], "fiend") -> 33

    whole_word (default True) wraps the pattern in \\b...\\b so "fiend" does not
    match "friends". Use for any "how many times" question.
    """
    import re
    pat = r"\b(?:" + pattern + r")\b" if whole_word else pattern
    return len(re.findall(pat, text, re.I))


def doc_mentions(text, names, window=200, max_hits=100):
    """Gather every passage mentioning an entity, given its aliases.

    Example: doc_mentions(context["context"], ["Victor", "Frankenstein", "my son"])
        -> [{"start": 5012, "match": "Frankenstein", "passage": "...200 chars around..."}]

    `names` is a list of alias strings for ONE entity (escaped literally). This is
    the starting move for persona-behavior extraction: collect everything a given
    character does/says, then read the passages.
    """
    import re
    alts = sorted((re.escape(n) for n in names if n), key=len, reverse=True)
    rx = re.compile(r"\b(?:" + "|".join(alts) + r")\b", re.I)
    out = []
    for m in rx.finditer(text):
        s = m.start()
        a, b = max(0, s - window), m.end() + window
        out.append({"id": a, "start": a, "end": b,
                    "match": m.group(0),
                    "passage": text[a:b].strip()})
        if len(out) >= max_hits:
            break
    _rlm_register([(o["start"], o["end"]) for o in out])
    return out
