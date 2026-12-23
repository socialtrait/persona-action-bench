"""Build the Hugging Face release of the persona-extraction dataset (socialtrait/persona-actions-360).

Reads the original experiment files, so the release matches the article:
  items  360 = 174 usable decisions from 12 public-domain novels + 186 from Scruples posts
  pairs  207 = 103 novel + 104 Scruples scored pairs (final, after the realism filter)

    python3 scripts/build_hf_release.py <out_dir>

Writes <out_dir>/items.jsonl and <out_dir>/pairs.jsonl. The dataset card (README.md) is kept next to
this script as hf_README.md and copied in.
"""
import json
import re
import shutil
import sys
from pathlib import Path

PV = Path.cwd()
R = PV / "benchmark_results"
WORKS = ["across_the_chasm", "days_journey", "desolate_splendour", "eighth_year", "marriage_of_susan",
         "partners_of_the_tide", "possession_delaroche", "servant_of_reality", "taming_of_nan",
         "the_pest", "the_tide_cram", "truthful_jane"]
NOVEL_PAIRS = "cfpairs_20261026_221334_norm_final.json"
SCRUPLES_ITEMS = "dilemmas_scruples__google_gemini_4_argon__n250_20261026_205840.json"
SCRUPLES_PAIRS = "cfpairs_20261026_221210_norm_final.json"


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def book_meta(path):
    head = Path(path).read_text(errors="ignore")[:6000]
    get = lambda k: (re.search(rf"^{k}:\s*(.+)$", head, re.M) or [None, None])[1]
    num = re.search(r"\[eBook #(\d+)\]", head)
    return {"title": get("Title").strip(), "author": get("Author").strip(),
            "gutenberg_id": int(num.group(1)) if num else None}


def novel_items():
    items = []
    for w in WORKS:
        d = json.load(open(R / f"trajectory_{w}__google_gemini_4_argon_v3.json"))
        meta = book_meta(PV / d["book"])
        for name, c in d["characters"].items():
            for t in c["trajectory"]:
                g, ei = t["checkpoint_grounding"], t["eval_item"]
                action = ei.get("gold_action_raw") or ei.get("gold_action")
                if not (g["leak_free"] and ei.get("gold_quote_grounded") and action):
                    continue
                cx = ei["context_so_far"]
                items.append({
                    "id": f"novel-{slug(w)}-{slug(name)}-{t['window_index']}",
                    "source": "novel",
                    "work": meta["title"], "author": meta["author"], "gutenberg_id": meta["gutenberg_id"],
                    "post_id": None,
                    "subject": name,
                    "decision_index": t["window_index"],
                    "stakes": t["fork"].get("stakes"),
                    "persona": {
                        "backstory": cx["backstory_so_far"],
                        "traits": [x["trait"] for x in cx["traits_so_far"]],
                        "relationships": [{"who": r["who"], "stance": r["stance_now"]}
                                          for r in cx["relationships_so_far"]],
                        "mood": cx["mood_now"],
                        "voice": None,
                    },
                    "situation": f"{cx['moment']} {cx['observation']}".strip(),
                    "action": action,
                    "action_quote": ei["gold_action_quote"],
                    "community_verdict": None,
                })
    return items


def scruples_items():
    items = []
    for x in json.load(open(R / SCRUPLES_ITEMS))["items"]:
        if not x["checks"].get("usable"):
            continue
        it, p = x["item"], x["item"]["persona"]
        items.append({
            "id": f"scruples-{x['post_id']}",
            "source": "scruples",
            "work": "Scruples anecdotes (r/AmItheAsshole)", "author": None, "gutenberg_id": None,
            "post_id": x["post_id"],
            "subject": "the narrator",
            "decision_index": 0,
            "stakes": None,
            "persona": {
                "backstory": p.get("self_description"),
                "traits": [v["value"] for v in p.get("values", [])],
                "relationships": [{"who": r["who"], "stance": r.get("stance")} for r in p.get("relationships", [])],
                "mood": (p.get("state_of_mind") or {}).get("state"),
                "voice": p.get("voice"),
            },
            "situation": it["situation"],
            "action": it["action"],
            "action_quote": it["action_quote"],
            "community_verdict": x.get("community_label"),
        })
    return items


def nullify(item):
    """Empty persona fields mean the text said nothing on that point before the decision: use null."""
    item["persona"] = {k: (v if v else None) for k, v in item["persona"].items()}
    return item


def pairs(file, source, by_action):
    out = []
    for p in json.load(open(R / file))["pairs"]:
        real = p.get("gold_raw") or p["gold"]
        item = by_action[(source, real)]
        out.append({
            "id": f"pair-{item['id']}",
            "item_id": item["id"],
            "source": source,
            "work": item["work"],
            "subject": item["subject"],
            "domain": p.get("domain"),
            "situation": p["situation"],
            "persona": p["persona"],
            "persona_changed": p["persona_alt"],
            "changed_axis": p["axis"],
            "change": p["change"],
            "change_direction": p["direction"],
            "action_real": p["gold"],
            "action_alternative": p["action_alt"],
            "action_real_full": real,
            "action_alternative_full": p.get("action_alt_raw") or p["action_alt"],
        })
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    items = [nullify(i) for i in novel_items() + scruples_items()]
    by_action = {(i["source"], i["action"]): i for i in items}
    prs = pairs(NOVEL_PAIRS, "novel", by_action) + pairs(SCRUPLES_PAIRS, "scruples", by_action)
    assert len({i["id"] for i in items}) == len(items), "duplicate item ids"
    for name, rows in (("items", items), ("pairs", prs)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(Path(__file__).with_name("hf_README.md"), out / "README.md")
    n = lambda rows, s: sum(r["source"] == s for r in rows)
    print(f"items {len(items)} (novel {n(items, 'novel')}, scruples {n(items, 'scruples')}); "
          f"pairs {len(prs)} (novel {n(prs, 'novel')}, scruples {n(prs, 'scruples')}) -> {out}")


if __name__ == "__main__":
    main()
