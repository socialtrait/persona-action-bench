# Persona Action Bench

Given a person and a situation, can a model pick the action that person took?
The same question is asked again with one persona trait changed. Both questions
use the same two choices, presented in both orders.

[Research article](https://research.socialtrait.ai/persona-extraction/) · [Persona Actions 360](https://huggingface.co/datasets/socialtrait/persona-actions-360)

## Run the benchmark

From the repository root, install with [uv](https://docs.astral.sh/uv/) and run the offline tests.

```sh
uv sync --locked --python 3.12
uv run python -m unittest discover -s tests -v
```

Set `API_KEY` in your environment. The default endpoint is OpenRouter.
For a local OpenAI-compatible server, set `API_BASE` to its URL including
`/v1` and use `API_KEY=local` if the server needs no authentication.
Set `MODEL` to a chat model your endpoint serves.

```sh
export MODEL='openai/gpt-4o-mini'
uv run persona-data --limit 2
uv run persona-bench --models "$MODEL" --concurrency 2
```

This downloads the released questions and scores two pairs. The default run
requests 10 choices per pair per model. Run `uv run persona-data` without a limit
to prepare all 207 pairs, then repeat the benchmark command. For offline input,
use `persona-data --input pairs.jsonl`. Pass comma-separated model IDs to compare models.

Each run writes scores and per-item predictions to `benchmark_results/counterfactual_*.json`.
Responses are cached under `benchmark_results/cache/`. Check the valid response count
before interpreting a run. API requests can incur charges.

| Score | Meaning |
| --- | --- |
| persona | Accuracy with the original persona and situation |
| cf | Accuracy with the changed persona, targeting the alternative |
| paired | Mean of persona and cf. Always picking the real action scores 0.5 |
| lift | Persona accuracy minus situation-only accuracy |
| realness_bias | Persona accuracy minus cf accuracy |
| blind | Accuracy with the original persona alone |
| options_only | Accuracy with the two choices alone |

For a new corpus, investigate leakage if options_only exceeds 0.55 or blind
exceeds 0.60. Report paired and realness_bias with lift.

## Extract your own decisions

Use UTF-8 text for a book. For Scruples anecdotes, put the original JSONL files
in `datasets/reddit_dilemmas/`. The reader selects HISTORICAL posts of 140–900 words.
Use either input or both. Only submit text you can share with the configured provider.

```sh
uv run persona-book --book novel.txt --model "$MODEL" --steps 4
uv run persona-posts --model "$MODEL" --n 5
```

Book extraction discovers characters, locates decisions and builds the persona
from earlier scenes. Post extraction cuts the text before the action. Both
check quoted evidence against the source. Inspect the trajectory or dilemmas
JSON in `benchmark_results/` before generating alternatives.

```sh
uv run persona-bench --gen --items 4 --gen-model "$MODEL" --normalize --norm-model "$MODEL"
```

Score the printed normalized file with `uv run persona-bench --pairs PATH --models "$MODEL"`.
The default input is the downloaded release when present. The original review
and filtering steps are in `persona_bench/review_alts.py` and `scripts/finalize_pairs.py`.

For recursive reading, first run persona-book on `datasets/literature_obscure/novel.txt`.
Then run `uv run python -m persona_bench.trajectory_rlm --books novel --model "$MODEL" --sub-model "$MODEL" --char-concurrency 1`.
It reuses the discovered cast. Pass `--corpus rlm` when generating pairs from that run.

The historical export script in `scripts/build_hf_release.py` requires the original
experiment files. The published benchmark runs without them. Source books, API keys,
model weights and experiment outputs are excluded from this repository.
