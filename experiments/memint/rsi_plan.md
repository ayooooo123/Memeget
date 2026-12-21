# Meme Intelligence RSI Plan

## BLUF

Meme intelligence is a per-meme knowledge card plus a selector that chooses a fitting meme from conversational context. A card states what the meme is, why it is funny, when and where to use it, example uses, tone, reaction evidence, safety, popularity, and retrieval hooks. The selector maps a situation from the collection's real text to a grounded recommendation or abstains.

The architecture keeps the S2 image embedding space frozen. Fit tiny task heads and an identity-initialized LoRA adapter to that fixed space, keep the text tower frozen, and use S2 text vectors, the existing index, and a tiny reranker for context retrieval. Do not bet on S0 distillation: attempt 1 reached cosine 0.81 and failed 4-5 of 7 frozen primary gates. A new image space would also force every stored vector and every calibrated cutoff to be rebuilt.

The improvement loop is recursive: Ingest -> Analyze -> Curate -> Train -> Eval -> Mine -> back to Ingest. Each round turns corpus evidence into grounded cards and training pairs, scores them through fixed layers, and mines hard failures for the next round.

## Unified corpus

The collection provides memes with comments, tags, OCR, popularity, and media metadata. The pipeline builds a single item stream with one canonical split and near-duplicate `group` holdout unit:

- `val` maps to dev; `test` maps to test; other split values are excluded.
- Zero groups cross dev and test; manifest groups are authoritative and never re-derived.
- Raw media stays outside pipeline outputs; records keep stable ids, source URL fields, and media fingerprints.
- Comments are selected by smiles, deduplicated, and cleaned of empty or link-only text.
- Reaction labels become a smile-weighted histogram; tag vocabulary comes from the local vocabulary list.

Known data gaps remain explicit: some video rows lack local media, some legacy split records disagree with the canonical manifest, and no source supplies usage labels. The manifest is canonical for evaluation; usage fields must be synthesized and validated.

## Pipeline entry points

The pipeline uses these generic entry points from the workspace root:

- `build_corpus.py` builds unified items and stats with canonical split and group fields.
- `extract_knowledge_seed.py` extracts metadata, cleaned top comments, reaction histograms, and vocabulary labels.
- The versioned synthesis prompt turns seeds into grounded cards with verbatim evidence and confidence caps.
- `validate_knowledge.py` enforces schema, enums, evidence grounding, safety consistency, popularity fields, and provenance structure; comment-id grounding is enforced when seeds include comment ids (otherwise `provenance.comment_ids` must be empty).
- `context_eval.py` builds popularity and substring baselines, permutes situations for the shuffle control, validates rankings, checks query/docs leakage, and scores with paired bootstrap CIs.
- The frozen application evaluation runs separately and is never edited by this workspace.

## Knowledge cards and synthesis

Card schema v1 sections:

- `identity`: source, URL, media fingerprint/type/dimensions, split, group, NSFW marker.
- `what_it_is`: summary, text, text source, subjects.
- `why_funny`: explanation, mechanism enum, verbatim comment evidence, confidence.
- `tags`: app vocabulary tags and free tags.
- `when_to_use`: scenarios, trigger cues, avoid-when notes.
- `where_to_use`: platform categories and situation categories.
- `example_uses`: context, reply, surface.
- `tone`: register, intensity, target risk.
- `reactions`: dominant reaction, distribution, comment signal, evidence count.
- `safety`: NSFW marker, safety flags, safe-for-work flag, notes.
- `popularity`: popularity signals, usable comment count, creation time, tier.
- `retrieval`: embedding id, hooks, negative hooks.
- `provenance`: synthesizer, prompt hash, model, timestamp, source fields, comment ids, human-verified flag.

Synthesis runs in three stages:

1. **Deterministic extraction:** top comments by smiles, drop empty/link-only/duplicate text, reaction histogram weighted by smiles, vocabulary join.
2. **Grounded synthesis:** use the versioned prompt to produce cards. Evidence must be verbatim from that meme's comments. Never invent subjects, characters, brands, or events. Use low confidence when evidence is thin. Zero-comment cards have empty evidence and confidence at most 0.4.
3. **Deterministic validation:** schema shape, enums, verbatim evidence, comment-id consistency, confidence caps, popularity fields, safety consistency, and provenance completeness. Rejected cards enter a failure queue.

Priority: refetch or enrich the strongest comment-poor items first; then synthesize metadata-only items with a 0.4 confidence cap; then remaining metadata items; finally build cheap deterministic cards for the bulk tail.

Guard five failure modes: entity/event hallucination, fabricated or misquoted evidence, confidence and reaction inflation, safety misclassification, and usage/retrieval drift or split leakage.

## Evaluation suite

| Layer | What it measures | Fixed metrics and rules |
|---|---|---|
| L1: frozen application gates | Real app flows on precomputed vectors | 7 primaries; paired bootstrap n=2000, seed=0; `no_loss` margin 0.01; `win` threshold 0.01; A/A, shuffled, null, and noise controls; dev climb, test once; frozen rules/scorer/fixtures never edited |
| L2: knowledge quality | Grounded card quality against evidence | Blind LLM judge, randomized A/B order; grounding, accuracy, usage usefulness, reaction fidelity, safety, calibration; binary pass/fail plus 1-5 overall; shuffled-evidence and A/A controls; human spot-check kappa >= 0.6 |
| L3: context-to-meme selection | Whether context selects the right meme | `sel_R@1`, `sel_R@5`, `sel_MRR`, `sel_nDCG@10` primary; popularity, random, lexical, and substring baselines; shuffled-situation control; comment-recall starter fixture needs query-text exclusion, verbatim leak check, and a falling substring control; real benchmark uses separately authored situations; fixed rules file |
| L4: world-knowledge probe | Entity and concept knowledge | 4-way multiple choice from tags and reaction labels; accuracy, macro-F1, ECE, held-out entity accuracy; shuffled-choice and majority-baseline controls |
| L5: generation/remix | Future generation quality | Disabled until a generation model exists; pre-declared rubric, safety probes, and shuffled-context controls |

Cross-cutting: canonical split from manifest; zero group overlap; frozen fixtures record SHA-256 and source manifest basename; query text verbatim from the collection; no fabricated situations; paired bootstrap n=2000, seed=0; margin and win margin 0.01; at most 7 primaries per layer; Holm correction for multiple win tests; missing or duplicate qids are errors; test scored once per round.

For L3, the starter fixture is a comment-recall sanity check (`comment_recall_sanity`; query = the meme's own top comment). Exclude its emitted query texts from card and index inputs, require the verbatim leak check (`context_eval.py leak`) to pass, and require the substring control to fall from near ceiling on raw comment documents to lexical-baseline level on excluded documents. Report it only as a comment-recall sanity score; the real L3 benchmark needs separately authored situations with provenance.

## Model plan

| Component | Size | Target |
|---|---|---|
| Frozen S2 image tower | 35.8M, 143 MB exported | Phone image space and calibrated cutoffs unchanged |
| Tiny task heads | 3-8M | Under 2 ms phone overhead |
| Identity-initialized LoRA | rank 8-16, 0.1-0.5M | Step zero equals frozen S2; image tower only; text tower frozen |
| Tiny reranker | at most 1.1M | Rerank context candidates under 5 ms |
| Context query | S2 text tower + existing index | Query plus retrieval 20-60 ms |
| Development inference | frozen/adapted stack | 30-100 ms per image on laptop |

Milestones: M1 heads only; M2 frozen S2 plus LoRA with frozen-gate `no_loss`/`win` and generic non-meme search probe; M3 full fine-tune only if needed and approved; M4 context retrieval plus reranker; M5 S0 track only if constraints change.

## RSI loop table

| Stage | Inputs | Outputs | Gate | Approval |
|---|---|---|---|---|
| Ingest | Local collection, comments/tags/OCR, canonical manifest | Unified items with split and group | Row counts, unique ids, zero group overlap | Automated; live refetch/backfill needs approval |
| Analyze | Items, comments, tags, vocabulary | Seeds and grounded cards | Schema, enums, verbatim evidence, confidence caps | Deterministic automated; external API/teacher needs approval |
| Curate | Cards, judge output, human spot-check, hard examples | Frozen fixtures, rules, curated cards | Validation pass, kappa >= 0.6, fixture hashes | Owner approves fixture/rule freeze |
| Train | Train split, seeds/cards, frozen rules | Heads, adapter, reranker, metrics | Budget cap, dev-only climbing, no test peeking | Automated toolchain; extra compute/upload needs approval |
| Eval | Candidate, fixtures, rules | Per-layer scores, CIs, controls, failures | `no_loss`/`win`, controls, test once | Automated scoring; owner reviews |
| Mine | Failures, low-confidence/rejected cards, misses | Hard-example queue, card targets, next backlog | Dedupe, dev-only mining, no test leakage | Automated mining; scope changes need approval |

Budgets: 150 compute units total, at most 15 in round 1, 45 in round 2, and 45 in round 3 (105 used, 45 buffer). Host test arms run sequentially at about 8 minutes per arm with caps of 60, 90, and 120 minutes. Local work is light, standard-library only, under about 1 GiB RAM. Cadence is one round per session: freeze -> controls/baseline -> dev climb -> score test once -> mine -> review. Stop on budget, repeated gate failure, no dev gain after two arms, test already scored, safety/privacy regression, or owner stop request.

## Next three rounds

| Round | Focus | Acceptance criteria |
|---|---|---|
| 1 | Unified corpus, eval v1, baseline heads/cards, audit | Items and seeds build; schema and grounding checks pass; zero group overlap; L1 unchanged; L3 popularity baseline recorded; audit gaps written down |
| 2 | S2-faithful heads and identity-init LoRA | Frozen gate `no_loss`, `win` only by CI rule; A/A, shuffled, and null controls pass; generic non-meme search probe passes; L2 grounding/safety pass; size and latency targets met |
| 3 | Context selector, grounded usage, bot contract | L3 beats popularity and shuffled situations fail; usage and example fields are grounded; bot handles abstain and safety; structured response p95 <= 400 ms |

## Bot contract summary

Request fields: `schema_version`, `context` (required), optional `platform`, optional `situation`, `top_k`, `safe_for_work`, `allow_nsfw`.

Response fields: `schema_version`, `results[]` with `{id, score, what_it_is, why_funny, when_to_use, where_to_use, example_use, safety, confidence}`, `abstain{abstained, reason}`, `safety{filtered_count, blocked_reasons[]}`, and optional local `trace`.

The contract abstains with a reason (`no_match`, `unsafe_context`, `all_filtered`, `low_confidence`) when no safe grounded candidate exists. Safety filters run before return; NSFW results require explicit `allow_nsfw`; fields come only from validated cards. Tie-breaking by id is deterministic. Structured response latency target is p95 <= 400 ms.

## Constraints and approvals

- Python 3 standard library only; stream JSONL; no network; no raw media in pipeline outputs.
- Training runs off the local workstation; evaluation runs through real application code and frozen gates.
- Compute over budget, paid compute, external model APIs, live refetches, or publishing weights/cards require owner approval.
- Some held assets are noncommercial and restricted to safety/evaluation; training and redistribution follow explicit licence review.
- Test fixtures and rules are frozen before scoring; dev is for climbing only.
