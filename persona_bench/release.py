"""Convert the published Persona Actions 360 pairs into benchmark input."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

URL = "https://huggingface.co/datasets/socialtrait/persona-actions-360/resolve/main/pairs.jsonl"


def convert(row):
    return {
        "id": row["id"],
        "item_id": row["item_id"],
        "src": "reddit" if row["source"] == "scruples" else row["source"],
        "work": row["work"],
        "subject": row["subject"],
        "domain": row["domain"],
        "situation": row["situation"],
        "persona": row["persona"],
        "persona_alt": row["persona_changed"],
        "axis": row["changed_axis"],
        "change": row["change"],
        "direction": row["change_direction"],
        "gold": row["action_real"],
        "action_alt": row["action_alternative"],
        "gold_raw": row["action_real_full"],
        "action_alt_raw": row["action_alternative_full"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="Local pairs.jsonl instead of downloading"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmark_results/release.json")
    )
    parser.add_argument(
        "--limit", type=int, help="Keep the first N pairs for a smoke test"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with args.input.open("rb") if args.input else urlopen(URL, timeout=60) as stream:
        pairs = [convert(json.loads(line)) for line in stream if line.strip()]
    if not pairs:
        parser.error("Empty pair file")
    pairs = pairs[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"gen_model": "Persona Actions 360", "pairs": pairs})
    )
    print(f"Wrote {len(pairs)} pairs to {args.output}")


if __name__ == "__main__":
    main()
