#!/usr/bin/env python3
"""Make the scored pair file: drop pairs whose alternate the blind realism review rated 1
(melodramatic / villainous / saintly / cartoonish). This is the step that turned the normalised
v3 novel pairs (110) into cfpairs_20261026_221334_norm_final.json (103).

    .venv/bin/python scripts/finalize_pairs.py <cfpairs_..._norm.json> <cfpairs_<raw>_review.json>

The review is run on the RAW pair file (review_alts.py), so its keys index the raw pairs; raw and
normalised pairs are matched on the untouched real action (gold_raw).
"""
import json, sys

norm_path, review_path = sys.argv[1], sys.argv[2]
norm = json.load(open(norm_path))
review = json.load(open(review_path))
raw = json.load(open(norm_path.replace("_norm", "").rsplit("/", 1)[0] + "/" + norm["normalized_from"]))
rating = {(p.get("gold_raw") or p["gold"]): review.get(str(i), {}).get("r_alt")
          for i, p in enumerate(raw["pairs"])}
keep = [p for p in norm["pairs"] if rating.get(p.get("gold_raw") or p["gold"]) != 1]
dropped = len(norm["pairs"]) - len(keep)
out = dict(norm, pairs=keep,
           filtered=f"dropped {dropped} pairs whose alternate was rated 1 (cartoonish) by review_alts")
path = norm_path.replace(".json", "_final.json")
json.dump(out, open(path, "w"), indent=2)
print(f"{len(norm['pairs'])} -> {len(keep)} pairs (dropped {dropped}) -> {path}")
