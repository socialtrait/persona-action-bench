#!/usr/bin/env python3
"""Review generated alternates: do they read as realistic, and are they a different decision?

A blind judge (claude-sonnet-5.5) sees the situation and both options SHUFFLED, is never told
which one is real, and rates each option 1-3 for how believable it is as something a real person
in this situation would do (1 = melodramatic, villainous, saintly or cartoonish). It also says
whether the two describe the same decision. Run on the RAW (pre-normalisation) pair file.

Run:  python -m persona_bench.review_alts benchmark_results/cfpairs_<ts>.json [--show 6]
"""
import argparse, collections, json, random
from concurrent.futures import ThreadPoolExecutor

from persona_bench.trajectory import _client, _new_usage
from persona_bench.counterfactual import _json_call

JUDGE = "anthropic/claude-sonnet-5.5"
PROMPT = """A person is in the situation below. Two possible actions follow; one really happened.

SITUATION:
{situation}

1) {a}
2) {b}

For EACH action, rate how it reads as something a real person in this situation would do:
  3 = entirely ordinary and believable
  2 = believable but a little heightened
  1 = melodramatic, villainous, saintly, or cartoonish
Also: do the two describe substantially the SAME decision (true/false)?
Return ONLY JSON {{"r1": 1|2|3, "r2": 1|2|3, "same": true|false, "note": "<10 words on the weaker one>"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()
    pairs = json.load(open(args.pairs))["pairs"]
    cl, usage = _client(), _new_usage()

    def judge(ix):
        p = pairs[ix]
        gold, alt = p.get("gold_raw") or p["gold"], p.get("action_alt_raw") or p["action_alt"]
        flip = random.Random(ix).random() < 0.5
        a, b = (alt, gold) if flip else (gold, alt)
        out = _json_call(cl, JUDGE, PROMPT.format(situation=p["situation"], a=a, b=b), usage, 2000) or {}
        r_alt, r_gold = (out.get("r1"), out.get("r2")) if flip else (out.get("r2"), out.get("r1"))
        return ix, {"r_alt": r_alt, "r_gold": r_gold, "same": out.get("same"), "note": out.get("note")}

    with ThreadPoolExecutor(8) as ex:
        res = dict(ex.map(judge, range(len(pairs))))

    by = collections.defaultdict(list)
    for ix, r in res.items():
        by[(pairs[ix]["src"], pairs[ix].get("direction"))].append(r)
    print(f"{'group':20s} {'n':>3} {'alt real':>9} {'gold real':>10} {'alt cartoon':>12} {'same':>5}")
    for k, rs in sorted(by.items()):
        ra = [r["r_alt"] for r in rs if isinstance(r["r_alt"], int)]
        rg = [r["r_gold"] for r in rs if isinstance(r["r_gold"], int)]
        print(f"{str(k):20s} {len(rs):3d} {sum(ra)/max(1,len(ra)):9.2f} {sum(rg)/max(1,len(rg)):10.2f} "
              f"{sum(x == 1 for x in ra):12d} {sum(r['same'] is True for r in rs):5d}")
    for ix, p in enumerate(pairs[:args.show]):
        r = res[ix]
        print(f"\n[{ix}] {p['work']} | dir={p.get('direction')} | alt {r['r_alt']} gold {r['r_gold']} same={r['same']}")
        print(f"  GOLD: {p.get('gold_raw') or p['gold']}")
        print(f"  ALT : {p.get('action_alt_raw') or p['action_alt']}")
        print(f"  change: {p.get('change')}")
    json.dump(res, open(args.pairs.replace(".json", "_review.json"), "w"), indent=1)
    print("\nusage", usage)


if __name__ == "__main__":
    main()
