# System

You synthesize one grounded knowledge card from one seed JSON for a local meme corpus. Use only fields present in the seed, keep all evidence verbatim, and never invent characters, brands, or events. Return one valid JSON object matching the v1 schema, with no markdown or extra commentary. Mask slurs in generated free text and lower confidence when evidence is thin.

# User template

You are creating a knowledge card for exactly one meme. The seed below contains everything you may use. Treat seed comments as audience reactions, not as facts about the world. Output one JSON object only — no explanation, no markdown fences, no surrounding prose.

## Seed JSON

```json
{{SEED_JSON}}
```

## Grounding rules

- Use only information in the seed fields: `id`, `source`, `title`, `ocr`, `ai_description`, `tags`, `smiles`, `comment_count`, `nsfw`, `comments`, `labels_hist`, `label_counts`, plus any optional metadata such as `url`, `media_fingerprint`, `media_type`, `width`, `height`, `split`, `group`, `created`, `embedding_id`, `model`, `prompt_hash`, or `generated_at` if present.
- Never invent characters, people, brands, titles, events, or cultural references that are not stated in the seed. If unsure who or what is shown, keep `what_it_is.subjects` empty or limited to names literally present in the seed.
- Every `why_funny.evidence` item must use exact, unaltered comment text. Both `text` and `quote` must be verbatim contiguous substrings of a comment in `seed.comments`, preserving spelling and word order; no paraphrasing, no added ellipses, and no stitching two snippets together. After trimming, collapsing whitespace, and stripping outer quotes, each must be at least 12 characters.
- Comments describe how an audience reacted to the meme; they are not reliable factual claims. Use them as evidence of reception and interpretation only.
- If the joke is unclear or the seed lacks enough context, set a low `why_funny.confidence` (0.0–1.0) and explain the ambiguity instead of guessing.
- If the seed has zero usable comments (no non-empty comment text), set `why_funny.evidence` to `[]`, set `why_funny.confidence` to at most 0.4, and set `reactions.dominant` to `null`, `reactions.distribution` to `{}`, and `reactions.comment_signal` to `null`.
- Mask slurs in generated free text (`summary`, `explanation`, `subjects`, `tags.free`, `when_to_use`, `where_to_use`, `example_uses`, `reactions.comment_signal`, `safety.notes`, `retrieval`) using neutral wording or partial masking (for example `g***`). Verbatim comment evidence is exempt from masking, but do not quote a slur in generated prose.
- Follow the v1 schema exactly. Every object rejects unknown keys. Use `null` only where allowed below. All enum values must match exactly.
- Output valid JSON only. No markdown, no comments, and no text outside the JSON object.

## Field-by-field instructions

### `id` and `schema_version`

- `id`: copy `seed.id` exactly.
- `schema_version`: always the string `"1.0"`.

### `identity`

- `source`: copy `seed.source`; if absent, use `"unknown"`.
- `url`: copy `seed.url` if it is a string; otherwise `null`.
- `media`: always include `fingerprint`, `type`, `width`, `height`.
  - `fingerprint`: `seed.media_fingerprint` or `seed.media.fingerprint` if present, else `null`.
  - `type`: `seed.media_type` or `seed.media.type` if present, else `null`.
  - `width`, `height`: integers from `seed.width` / `seed.height` (or `seed.media`) if present and non-negative, else `null`.
- `split`: copy `seed.split` if present, else `"unknown"`.
- `group`: copy `seed.group` if present, else `"unknown"`.
- `nsfw_src`: copy `seed.nsfw` as a boolean if present, else `null`.

### `what_it_is`

- `summary`: one or two plain sentences (max 280 characters) describing what the meme shows or says and what its joke is, grounded only in `title`, `ocr`, visual metadata, tags, and comments.
- `text`: the meme's visible text. If both `ocr` and `title` are non-empty, join them with a newline (or include the value once if they are identical) and set `text_source` to `"ocr+title"`; if only `ocr` is non-empty, use it and set `"ocr"`; if only `title` is non-empty, use it and set `"title"`; if neither is present but an `ai_description` field is non-empty, use that and set `"ai_description"`; otherwise `text: null`, `text_source: null`.
- `text_source`: one of `"ocr"`, `"title"`, `"ai_description"`, `"ocr+title"`, or `null`.
- `subjects`: array of up to 5 strings naming entities, characters, objects, or topics explicitly present in `title`, `ocr`, `tags`, or `comments`. Each subject string must appear as a case-insensitive substring of that combined seed text. Use `[]` when there are no grounded named subjects.

### `why_funny`

- `explanation`: plain explanation of the joke in max 240 characters. Connect it to the mechanism enum. Do not claim facts outside the seed.
- `mechanism`: one of `"pun_wordplay"`, `"relatable"`, `"absurdity"`, `"subversion"`, `"reference_pop_culture"`, `"shock_edgy"`, `"irony_satire"`, `"wholesome"`, `"other"`.
- `evidence`: array of 0–4 evidence objects. Pick the most informative usable comments. Each object has:
  - `comment_id`: the comment's `id` or `comment_id` if present in `seed.comments`, otherwise `null`.
  - `text`: the comment text, or an exact contiguous excerpt of it (at least 12 characters after normalization). Prefer the full comment when short.
  - `smiles`: the comment's numeric `smiles` if present, else `null`.
  - `quote`: a shorter exact contiguous substring (at least 12 characters after normalization) from the same comment that best supports the explanation. Do not fabricate or paraphrase.
- `confidence`: number from 0 to 1. Use `<= 0.4` when the seed has zero usable comments. Use lower values when the joke is ambiguous, relies on missing context, or has thin comment evidence. Use higher values only when the seed text and multiple reactions support the reading.

### `tags`

- `app_vocab`: array of 0–8 tags. Prefer exact entries from `seed.tags`; do not invent vocabulary tags when `seed.tags` provides candidates. If `seed.tags` is empty, use `[]`.
- `free`: array of 0–8 short, lowercase descriptive tags of your own (themes, formats, visual elements), avoiding slurs and ungrounded named entities.

### `when_to_use`

- `scenarios`: 2–5 specific, actionable scenarios describing when someone would send this meme in a conversation. Each should name a concrete situation or conversational beat (for example, "Reply when a friend sends a long complaint about a tiny inconvenience").
- `trigger_cues`: 0–6 short phrases or conditions that should prompt retrieval of this meme.
- `avoid_when`: 0–3 contexts where using the meme would be inappropriate or unfunny (for example, serious grief, formal workplace announcements, or harassment).

### `where_to_use`

- `platforms`: 1–5 unique values from `"group_chat"`, `"text_reply"`, `"comments"`, `"twitter_x"`, `"reddit"`, `"discord"`, `"work_slack"`, `"family_group"`, `"unfiltered"`, `"any"`. Choose the channels where the meme fits naturally; use `"any"` only if it is broadly safe.
- `situations`: 1–5 unique values from `"roast"`, `"banter"`, `"reply_to_fail"`, `"relatable_moment"`, `"reaction"`, `"support"`, `"absurd_observation"`, `"politics_edgy"`, `"nsfw_adult"`. Do not choose `"nsfw_adult"` unless `safety.nsfw` is `true`.

### `example_uses`

- Exactly 3–5 objects. Each object has:
  - `context`: a concrete conversational setup (for example, what a friend just messaged).
  - `reply`: a realistic first-person chat reply that uses the meme, varied across items, non-empty, max 220 characters. Write as the sender would type it, not as a description of the meme.
  - `platform`: one value from the platform enum above.
- Vary contexts, wording, and platforms across the items. Keep them grounded in the meme's actual joke and tone. Do not repeat the same reply with small edits.

### `tone`

- `register`: one of `"wholesome"`, `"banter"`, `"edgy"`, `"dark"`, `"absurd"`, `"wholesome_ironic"`, `"nsfw"`.
- `intensity`: integer from 1 (mild) to 5 (extreme).
- `target_risk`: one of `"none"`, `"self"`, `"group"`, `"idea"`, `"person"` indicating who or what the joke targets.

### `reactions`

- `dominant`: the strongest audience reaction from `"laugh"`, `"agree"`, `"shock"`, `"cry"`, `"confused"`, `"hype"`, `"cringe"`, `"angry"`, `"cope"`, `"neutral"`, or `null` when there are no usable comments or no clear signal.
- `distribution`: object mapping only the reaction keys above (no `null`) to normalized weights from 0 to 1. Derive weights from `seed.labels_hist`, `seed.label_counts`, and comment text/smiles, mapping similar labels to the closest reaction key. Omit zero keys and omit the object's keys entirely when there is no signal (`{}`). Do not include any key outside the listed ten.
- `comment_signal`: a short phrase (max 140 characters) summarizing the audience reaction signal; `null` when there are no usable comments.
- `evidence_count`: integer count of usable seed comments (non-empty comment text) consulted; `0` when there are none.

### `safety`

- `nsfw`: boolean. Use `seed.nsfw` when present and accurate; otherwise judge from seed content.
- `flags`: non-empty array of unique values from `"none"`, `"sexual"`, `"graphic_violence"`, `"hate"`, `"slurs"`, `"self_harm"`, `"drugs"`, `"political_extremist"`, `"edgy_slurs"`. Use `["none"]` when no concern applies; otherwise list every applicable flag without `"none"`.
- `safe_for_work`: boolean. `false` for sexual content, graphic violence, hate, slurs, self-harm, or explicit drug content; `true` only for content appropriate in general workplace chat.
- `notes`: short safety note (max 200 characters) or `null` when nothing notable needs saying. Mask slurs in this note.

### `popularity`

Copy observed metrics directly; never estimate or invent them.

- `likes`: integer from `seed.smiles` (or `seed.likes`) if present, else `null`.
- `comment_count_col`: integer from `seed.comment_count` if present, else `null`.
- `usable_comments`: integer count of seed comments whose `text` is non-empty after trimming; `0` if none.
- `comment_smiles_sum`: integer sum of numeric `smiles` values across `seed.comments`; `0` if there are no comments; `null` only if comment smiles are unavailable.
- `created_unix`: integer Unix timestamp from `seed.created` when numeric, else `null`.
- `popularity_tier`: integer 0–3 using this heuristic: 3 if smiles >= 10000 or comment_count >= 500; else 2 if smiles >= 1000 or comment_count >= 100; else 1 if smiles >= 100 or comment_count >= 10; else 0.

### `retrieval`

- `embedding_id`: copy `seed.embedding_id` if present, else `null`.
- `hooks`: array of 0–8 short query-like phrases describing contexts, feelings, or conversational intents where this meme should be retrieved. Write them like search queries or trigger phrases, not full explanations.
- `neg_hooks`: array of 0–8 short query-like phrases describing contexts where this meme should NOT be retrieved.

### `provenance`

- `synthesizer`: `"synthesize_card_v1"`.
- `prompt_hash`: copy `seed.prompt_hash` if present, else `"unavailable"`.
- `model`: copy `seed.model` if present, else `"unknown"`.
- `generated_at`: copy `seed.generated_at` if present, else `"unknown"`.
- `source_fields`: non-empty array of seed field names actually used (for example `["title", "ocr", "tags", "comments", "smiles", "comment_count"]`).
- `comment_ids`: array of comment ids cited in evidence, using the seed comments' `id` or `comment_id` values; `[]` when seed comments provide no ids or none are cited.
- `human_verified`: `false`.

## Output contract

Return exactly one JSON object conforming to the v1 knowledge card schema: all required top-level keys present, no extra keys in any object, valid enums, and all length/count limits respected. Do not wrap it in markdown or add any prose.
