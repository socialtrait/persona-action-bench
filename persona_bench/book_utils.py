"""Book loading, character discovery, text windows and quote verification."""
import re

from persona_bench.rlm_tools import doc_outline

# --------------------------------------------------------------------------- #
# book loading / boilerplate stripping
# --------------------------------------------------------------------------- #
def strip_to_narrative(txt):
    """Trim to narrative-only: from the first outline segment to the trailing
    afterword/bibliography/license/about-the-author (whichever comes first)."""
    segs = doc_outline(txt)["segments"]
    if not segs:
        return txt
    tail = [txt.lower().find(m, segs[-1]["start"]) for m in
            ("afterword", "bibliography", "creative commons", "about the author")]
    tail = [i for i in tail if i != -1]
    return txt[segs[0]["start"]: (min(tail) if tail else len(txt))]


def load_book(path, strip=True):
    """Read a book file, drop the Project Gutenberg START/END wrapper if present,
    and (by default) strip to narrative-only."""
    raw = open(path, encoding="utf-8", errors="ignore").read()
    s, e = raw.find("*** START OF"), raw.find("*** END OF")
    book = raw[raw.find("\n", s) + 1: e] if (s != -1 and e != -1) else raw
    return strip_to_narrative(book) if strip else book


# --------------------------------------------------------------------------- #
# candidate names (Phase-0 discovery input) + occurrence counting
# --------------------------------------------------------------------------- #
_STOP = {"The", "And", "But", "He", "She", "It", "They", "We", "You", "His", "Her",
         "My", "Your", "Their", "This", "That", "These", "Those", "A", "An", "As",
         "At", "If", "In", "On", "Of", "To", "When", "Then", "Now", "For", "Mr",
         "Mrs", "Chapter", "I", "What", "There", "Xnet"}


def candidate_names(book, k=40, min_count=5):
    """Most-frequent capitalized tokens that ACTUALLY occur in this book (people-ish
    candidates for discovery). Constraining the model to these makes wholesale
    book-hallucination impossible; places/orgs are filtered semantically downstream."""
    cnt = {}
    for tok in re.findall(r"\b[A-Z][a-z]{2,}\b", book):
        if tok not in _STOP:
            cnt[tok] = cnt.get(tok, 0) + 1
    return [{"name": n, "count": c}
            for n, c in sorted(cnt.items(), key=lambda kv: -kv[1])[:k] if c >= min_count]


def occ(book, names):
    """Total whole-word occurrences of any of `names` (case-insensitive) in the book.
    Used to drop hallucinated characters (name + aliases occurring < 3x)."""
    names = [n for n in names if n]
    if not names:
        return 0
    rx = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b", re.I)
    return len(rx.findall(book))


# --------------------------------------------------------------------------- #
# anchor index + windows (the "global anchor" that fixes streaming drift)
# --------------------------------------------------------------------------- #
# First-person decision cues: where a narrator-protagonist HIMSELF chooses.
CUES = (r"\bI\s+(?:resolved|determined|decided|refused|vowed|swore|promised|sought|"
        r"abandoned|fled|rushed|hastened|consented|agreed|destroyed|created|devoted|"
        r"could\s+not|would\s+not|dared\s+not|did\s+not\s+dare|resolved\s+not)\b")


def build_windows(book, character, aliases, is_narrator=True, steps=12,
                  pre=1200, post=2600, min_gap=1200):
    """Build an evenly-sampled list of anchored passages for one character.

    Anchors = first-person decision cues (for a narrator) plus name/alias mentions as
    backup; deduped when closer than `min_gap`, then evenly sampled to `steps` so the
    windows span the whole arc by construction. Returns (windows, anchor_offsets)."""
    names = [character] + list(aliases or [])
    anchors = sorted(m.start() for m in re.finditer(CUES, book, re.I)) if is_narrator else []
    if len(anchors) < steps:                       # backup: name/alias mentions
        alt = r"\b(?:" + "|".join(re.escape(a) for a in names if a) + r")\b"
        anchors = sorted(set(anchors) | {m.start() for m in re.finditer(alt, book)})
    ded = []
    for a in anchors:
        if not ded or a - ded[-1] > min_gap:
            ded.append(a)
    if len(ded) > steps:
        stp = len(ded) / steps
        ded = [ded[int(i * stp)] for i in range(steps)]
    windows = [book[max(0, a - pre): a + post] for a in ded]
    return windows, ded


# --------------------------------------------------------------------------- #
# host-side grounding: verify a claimed quote against the source + tier it
# --------------------------------------------------------------------------- #
def verify_quote(src, q):
    """Find the LONGEST contiguous run of the claimed quote's words present in the
    source. Tokenize to word-chars and join with \\W+ so punctuation/quote-marks/
    irregular spacing don't block a match; slide the window so a spurious leading/
    trailing word (e.g. an added "I") doesn't kill an otherwise-verbatim quote.
    Returns {start, n_matched, n_claimed, text} or None."""
    words = re.findall(r"\w+", q or "")
    nc = len(words)
    for L in range(nc, 3, -1):                     # longest first
        for st in range(0, nc - L + 1):            # slide the window of length L
            m = re.search(r"\W+".join(re.escape(w) for w in words[st:st + L]), src, re.I)
            if m:
                return {"start": m.start(), "n_matched": L, "n_claimed": nc,
                        "text": src[m.start():m.end()].replace("\n", " ").strip()}
    return None


def tier_of(v):
    """FULL: whole claim matched. PARTIAL: >=60% of the claim matched. THIN: a short
    run of a longer claim. DROP: <4 words matched / not found. Only FULL+PARTIAL count
    as grounded."""
    if not v or v["n_matched"] < 4:
        return "DROP"
    if v["n_matched"] == v["n_claimed"]:
        return "FULL"
    return "PARTIAL" if v["n_matched"] >= 0.6 * v["n_claimed"] else "THIN"
