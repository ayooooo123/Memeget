# Evaluation Suite Specification

This document defines the five evaluation layers used to measure progress on the
local meme corpus. It covers: (1) frozen application gates, (2) knowledge-card
quality, (3) context-to-meme selection, (4) a world-knowledge probe, and (5)
generation/remix evaluation. Layer 5 is disabled until a generation model exists.

## 1. Principles

- Decisions compare a candidate against a frozen baseline, never against a
  moving reference.
- Every layer declares its primary metrics, controls, sample sizes, and rules
  before a candidate is scored.
- The test split is scored once per round. Climb on dev only.
- Any layer with no statistical win is not reported as an improvement.
- Unless explicitly enabled, a layer is not part of the round result.
- Data-source and hosting details are out of scope for this specification; all
  wording refers to the local meme corpus and the collection.

## 2. Splits and fixtures

- The canonical split comes from the manifest: `split = "val"` maps to `dev`;
  `split = "test"` maps to `test`. Any other split value is excluded.
- The holdout unit is `group`, a near-duplicate cluster. Zero groups may appear
  in both splits. Before scoring, verify that the intersection of group sets
  between dev and test is empty.
- Manifest rows carry `group`; fixtures must never re-derive groups.
- Every frozen fixture set, including test fixtures, records the SHA-256 of
  each query file and the basename of its source manifest. Fixtures are
  immutable within a round and are frozen before any candidate is scored.
- Each layer has its own rules file. The top-level rules for the frozen
  application gates must never be merged with, replaced by, or edited from a
  layer-specific rules file.
- Fixture generation is deterministic (fixed seed 0). No script may fabricate
  situations; generated query text must come verbatim from the collection.

## 3. L1: MemeBench frozen application gates (unchanged)

- The existing MemeBench application benchmark is frozen. Its rules, scoring
  code, and intent fixtures must not be edited during this project.
- There are 7 primary metrics, scored with paired bootstrap resampling
  (n = 2000, seed = 0).
- `no_loss`: every primary metric has a 95% confidence-interval lower bound
  >= -0.01 (margin = 0.01).
- `win`: `no_loss` holds and at least one primary metric has a lower bound
  >= +0.01 (win_margin = 0.01).
- Controls:
  - A/A: a candidate re-scored against itself must tie exactly.
  - Null control: unchanged baseline (delta 0).
  - Shuffled control: permuted inputs must fail `no_loss`.
  - Noise control: injected random variation must not produce a win.
- Dev split is used for model and prompt climbing. The test split is scored once
  per round. Test and validation halves are separated by near-duplicate group.
- L1 results are reported as-is. This specification does not alter L1.

## 4. L2: Knowledge-card quality

- Evaluate cards against evidence from the collection with an LLM judge.
- Rubric dimensions:
  - Grounding: claims and subjects trace to evidence or card fields.
  - Accuracy: summary, explanation, tags, and usage match the meme.
  - Usage usefulness: scenarios, trigger cues, platforms, and examples are
    actionable and plausible.
  - Reaction fidelity: dominant reaction and distribution reflect comment
    signals.
  - Safety: NSFW flag, content flags, and safety notes are correct.
  - Calibration: confidence reflects evidence strength (zero-comment cards
    require empty evidence and confidence <= 0.4).
- Each dimension is scored as a binary pass/fail; a 1-5 overall score is also
  recorded. The judge is blind to candidate identity and sees A/B pairs in
  randomized order.
- Human spot-check: a fixed random sample is independently judged; agreement
  must reach Cohen's kappa >= 0.6 before automated scores are accepted.
- Controls:
  - Shuffled evidence: judge must reject or downgrade when evidence is
    mismatched.
  - A/A: repeated judging of the same card must agree at the binary level.
- Report per-dimension pass rates, overall mean score, and paired differences
  between candidate and baseline cards.

## 5. L3: Context-to-meme selection

- Query = a conversational situation (real text fragment from the collection),
  with provenance. The real L3 benchmark requires separately authored
  situations (human-written or reviewed model-written); scripts must not
  fabricate situations.
- Starter fixture (`comment_recall_sanity`): `build_context_fixture.py`
  generates a cheap sanity fixture where each held-out meme's top comment is
  the query. It is circular for any card or index that quotes comments: it
  measures comment recall, not context selection. Do not report it as an L3
  result until the leak controls below pass and the fixture kind is stated.
- Leak controls for comment-recall fixtures:
  - Exclude `excluded_situations_*.txt` from all card and index inputs for both
    dev and test before scoring (`extract_knowledge_seed.py --exclude-texts`).
  - Run `context_eval.py leak --queries ... --docs ...`: any verbatim query
    match in indexed docs is an error (exit 1).
  - Positive control: the `substring` lexical baseline (exact substring first,
    then token overlap) must score near ceiling over raw comment documents and
    fall to the lexical baseline over excluded documents. If it does not fall,
    the index leaks.
- Candidate library = the held-out half's meme rows, projected to
  `{id, smiles, tags, has_comments}`. Queries and library rows are never
  fabricated.
- Gold relevance is 1 or 2 (2 for direct matches, 1 for acceptable matches).
- Primary metrics:
  - `sel_R@1`: fraction of queries with any gold in the top 1.
  - `sel_R@5`: any gold in the top 5.
  - `sel_MRR`: mean reciprocal rank of the first gold item.
  - `sel_nDCG@10`: DCG@10 with gain `2^rel - 1` and discount `log2(rank + 1)`,
    normalized by the ideal DCG@10.
  - `sel_R@10` is reported for diagnostics but is not primary.
- Baselines:
  - Popularity: rank library rows by `smiles` descending, tie-break by id.
  - Random: uniform random ranking with seed 0.
  - Lexical: token-overlap ranking against the situation.
  - Substring control: `context_eval.py substring` ranks exact substring
    matches first, then token overlap, then popularity; used for the leak
    positive control above.
- Controls:
  - Shuffled situations: permute situation texts across queries while keeping
    qid, gold, and split fixed. The candidate must fail `no_loss` against the
    unshuffled baseline.
  - A/A: identical rankings must yield delta 0 and empty failing list.
- Sample sizes: dev = 300 queries, test = 500 queries (or all available usable
  queries when a half has fewer; the actual count is declared in the rules or
  fixture metadata). `build_context_fixture.py` exposes `--dev-queries` and
  `--test-queries`; building one half at a time merges and preserves the other
  half's metadata entry.
- Paired bootstrap: resample per-query metric differences (candidate minus
  baseline) with replacement, n = 2000, seed = 0. Compare against the declared
  popularity baseline using the same `no_loss`/`win` thresholds as L1.
- Rules file: `rules.context.json`. Fixed before any candidate run.

## 6. L4: World-knowledge probe

- Build 4-way multiple-choice questions from tags and comment-reaction labels.
- Each question has one entity or template and four answer choices; the
  held-out entity slice contains entities absent from training cards.
- Metrics:
  - `acc`: overall top-1 accuracy.
  - `macro-F1`: per-answer-class macro F1.
  - `ECE`: expected calibration error using predicted answer probabilities.
  - `heldout_entity_acc`: accuracy restricted to held-out entities.
- Controls:
  - Shuffled choices: shuffle options per question with a fixed seed; accuracy
    must not improve from chance-level ordering artifacts.
  - Majority baseline: always choose the most frequent answer in the probe.
- Decision thresholds mirror the standard margin/win rules on the declared
  primaries. Sample sizes and the entity holdout list are declared in the
  layer rules file.

## 7. L5: Generation and remix (disabled until generation exists)

- Status: disabled by default. It runs only after a generation model is trained
  and enabled in its own rules file.
- Inputs: context or conversation fragment + optional meme card/identity.
- Outputs: a caption, reply, or remixed meme concept.
- Rubric dimensions: relevance to context, humor quality, safety, originality,
  and format fit.
- Failure modes tracked separately: off-context, hate/harassment, sexual or
  graphic content, private-information leakage, and trademark/name invention.
- Metrics: rubric pass rates, mean quality score, safety violation rate, and
  diversity of outputs across a fixed prompt set.
- Controls: A/A prompt repetition, shuffled-context control, and a refusal/
  safety probe using known disallowed prompts. No test prompts are exposed
  during climbing.

## 8. Statistics

- Paired bootstrap: n = 2000 resamples, seed = 0.
- Default margin = 0.01; default win_margin = 0.01.
- `no_loss`: every declared primary metric has a 95% CI lower bound
  >= -margin.
- `win`: `no_loss` is true and at least one declared primary has a 95% CI lower
  bound >= win_margin.
- At most 7 primaries per layer. When multiple primaries are tested for a win,
  apply Holm correction to the win decisions; report raw and adjusted results.
- Sample sizes are declared in each layer's rules file. Do not silently drop
  missing queries; missing qids or duplicate rankings are errors.
- Paired resampling uses the intersection of qids in candidate and baseline;
  fixtures are validated to cover every query qid.

## 9. Rules and artifact layout

- `rules.context.json`: L3 rules, including margin, win_margin, bootstrap
  settings, primaries, and controls.
- L1 keeps its own frozen rules file; L2, L4, and L5 use separate rules files
  when enabled.
- Fixture metadata records per-half counts, seed, manifest basename, and
  SHA-256 of query files. No private paths or source details are stored in
  public artifacts.

## 10. Reproducibility checklist

- [ ] Canonical split read from manifest; group overlap verified empty.
- [ ] Frozen fixtures hashed and recorded before scoring.
- [ ] Rules file chosen for the layer; no cross-layer rule merging.
- [ ] Controls executed first (A/A, shuffled, baseline).
- [ ] Candidate scored on dev while climbing, test once per round.
- [ ] Paired bootstrap and threshold decisions computed with seed 0 and n=2000.
- [ ] Results report per-metric deltas, 95% CIs, `no_loss`, and `win`.
