---
license: apache-2.0
language:
- en
pretty_name: Persona Actions 360
size_categories:
- n<1K
task_categories:
- text-classification
- multiple-choice
tags:
- persona
- role-playing
- theory-of-mind
- decision-making
- literature
configs:
- config_name: items
  default: true
  data_files:
  - split: test
    path: items.jsonl
- config_name: pairs
  data_files:
  - split: test
    path: pairs.jsonl
---

# Persona Actions 360

These are 360 real decisions made by people in stories. Each one records who the person was up to that
point, the situation they faced, and what they actually did. We extracted them from 12 public-domain
novels (174 decisions by 24 people) and from first-person posts in Scruples (186 decisions).

A language model read each text and wrote the persona and situation from passages before the decision.
The action is quoted from the text. We checked every quote against the source and dropped any decision
whose persona gave the action away.

## Configs

### `items` (360 rows)

The extracted data. Nothing in it is invented: every field is written from the source text or quoted
from it.

| Field | Description |
|---|---|
| `id` | Item id |
| `source` | `novel` or `scruples` |
| `work`, `author`, `gutenberg_id` | Book title, author and Project Gutenberg number (novels only) |
| `post_id` | Scruples post id (Scruples only) |
| `subject` | The person making the decision ("the narrator" for posts) |
| `decision_index` | Order of the decision within the person's story (novels) |
| `stakes` | How much the decision matters, rated by the model from 1 to 5; we kept only 3 and above (novels) |
| `persona.backstory` | Who the person is, from the text before the decision |
| `persona.traits` | Traits (novels) or values (posts) shown so far |
| `persona.relationships` | People in their life and where each relationship stands now |
| `persona.mood` | Their state of mind just before the decision |
| `persona.voice` | How they write (posts only) |
| `situation` | What they face, written without the choice they made |
| `action` | What they did |
| `action_quote` | The passage the action was read from, word for word |
| `community_verdict` | Scruples' community judgement of the post (posts only) |

A persona field is null when the text says nothing on that point before the decision. This is common
for posts, which often open straight with the dilemma.

In the novels, a person can appear several times. Their persona is rebuilt at each decision, so it
reflects what has happened to them up to that point in the book.

### `pairs` (207 rows)

Two-option questions built from a random sample of items (103 novel, 104 Scruples). Each pair adds
generated text:

| Field | Description |
|---|---|
| `item_id` | The item the pair was built from |
| `situation`, `persona` | As shown to the model under test |
| `action_real` | The real action, edited to match the alternative in length and style |
| `action_alternative` | A plausible action the person did not take, written by a model |
| `persona_changed` | The persona with one trait changed so that the alternative becomes the likely choice |
| `changed_axis`, `change`, `change_direction` | Which trait was changed and how |
| `action_real_full`, `action_alternative_full` | Both actions before the length edit |
| `domain` | Area of life (posts only) |

A model that uses the persona should pick `action_real` given `persona`, and `action_alternative`
given `persona_changed`. We removed pairs whose alternative a blind review rated as cartoonish.

## Usage

```python
from datasets import load_dataset

items = load_dataset("socialtrait/persona-actions-360", "items", split="test")
pairs = load_dataset("socialtrait/persona-actions-360", "pairs", split="test")
```

## How it was made

- **Extraction:** `google/gemini-4-argon` found each book's main people and their high-stakes
  decisions, then built each persona in reading order and wrote each situation from the text before
  the action. For posts, the same steps run on one decision per post.
- **Checks:** code matched every quote against the source text. We kept a decision only if its action
  quote was found in full and its persona did not leak the action.
- **Pairs:** `google/gemini-4-argon` wrote the alternatives and changed personas, and
  `anthropic/claude-sonnet-5.5` edited the two actions in each pair to similar length and style.

## Sources and licence

Released under Apache-2.0.

- **Novels:** 12 realist novels from Project Gutenberg, by authors born between 1840 and 1895, one book
  per author. The texts are in the public domain in the United States, but may still be in copyright
  elsewhere.
- **Posts:** Scruples anecdotes (Lourie, Le Bras and Choi, 2021), released by AI2 under Apache-2.0.

| Book | Author | Gutenberg # |
|---|---|---|
| Across the Chasm | Julia Magruder | 63250 |
| The day's journey | Netta Syrett | 71317 |
| Desolate splendour | Michael Sadleir | 77432 |
| The Eighth Year | Philip Gibbs | 51926 |
| The marriage of Susan | Helen Reimensnyder Martin | 77875 |
| Partners of the tide | Joseph Crosby Lincoln | 78581 |
| Possession | Mazo De la Roche | 78850 |
| A servant of reality | Phyllis Bottome | 79009 |
| The taming of Nan | Ethel Carnie Holdsworth | 78408 |
| The Pest | W. Teignmouth Shore | 50453 |
| The tide | Mildred Cram | 78615 |
| Truthful Jane | Florence Morse Kingsley | 52447 |

## Limitations

- The data is small: 360 decisions, from 24 people in novels and 186 posts.
- Personas and situations are written by a model. Quotes are checked, but a summary can still be
  wrong about emphasis or tone.
- The novels are early-20th-century fiction, and the posts are from one online community, so both
  carry the norms of their time and place.

## References

Lourie, N., Le Bras, R. and Choi, Y. Scruples: A Corpus of Community Ethical Judgments on 32,000
Real-Life Anecdotes. AAAI, 2021.
