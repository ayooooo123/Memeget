# Meme Intelligence Pipeline

This workspace builds a knowledge layer over the local meme corpus and a selector that picks a fitting meme from conversational context. The corpus contains memes with comments, tags, OCR, and popularity signals. The pipeline runs with Python 3 standard library only, keeps raw media out of its outputs, and does not use the network.

## What meme intelligence means here

For each meme, a knowledge card records:

- **What it is:** summary, visible or textual content, subjects, and tag vocabulary.
- **Why it is funny:** mechanism, explanation, confidence, and verbatim evidence from comments.
- **When and where to use it:** scenarios, trigger cues, situations, and things to avoid.
- **Example uses:** context, reply text, and surface for the card.
- **Tone, reactions, safety, popularity, and retrieval hooks:** structured fields that support filtering and retrieval.

A context-to-meme selector takes a real conversational situation, ranks candidate memes from the collection, and returns a grounded choice or abstains.

## Pipeline flow

```text
local meme corpus + comments/tags/OCR + canonical manifest
                  |
                  v
          build_corpus.py  -----> data/items.jsonl
                  |
                  v
   extract_knowledge_seed.py --> data/seeds.jsonl
                  |
                  v
   deterministic seed extraction + grounded synthesis
   prompts/synthesize_card_v1.md
                  |
                  v
          data/cards.jsonl
                  |
                  v
      validate_knowledge.py ----> validated cards + reject queue
                  |
                  v
    context queries + library + candidate rankings
                  |
                  v
          context_eval.py  ----> selection metrics and controls
```

## How to run

Run commands from this workspace. Generic command names and relative paths. This folder holds the card contract (schema, prompt, validator), evaluation scripts, and docs; the corpus assembly scripts (`build_corpus.py`, `extract_knowledge_seed.py`) are workspace-internal and not included in this folder.

1. Build the unified corpus items with canonical splits and near-duplicate groups:
   ```sh
   python3 build_corpus.py --out data
   ```
   This writes `data/items.jsonl` and `data/stats.json`.
2. Extract deterministic seeds for card synthesis:
   ```sh
   python3 extract_knowledge_seed.py --seeds data/seeds.jsonl --source all
   ```
   Seed extraction selects top comments by smiles, drops empty, link-only, and duplicate text, builds a smile-weighted reaction histogram from reaction labels, and joins vocabulary labels.
3. Synthesize cards with the versioned prompt:
   ```text
   prompt: prompts/synthesize_card_v1.md
   input:  data/seeds.jsonl
   output: data/cards.jsonl
   ```
   Evidence must be verbatim from the meme's comments. The synthesizer must not invent subjects, characters, brands, or events. Cards for items with no comments have empty evidence and confidence at most 0.4. Usage fields are synthesized, not assumed to exist in source metadata.
4. Validate cards deterministically:
   ```sh
   python3 validate_knowledge.py --cards data/cards.jsonl --seeds data/seeds.jsonl --schema schema/knowledge_card.schema.json
   ```
   Validation checks schema shape, enum values, verbatim evidence, confidence caps, safety consistency, popularity fields, and provenance structure. Comment-id grounding is enforced when seeds include comment ids; when a seed has no comment ids, `provenance.comment_ids` must be empty.
5. Evaluate context-to-meme selection:
   ```sh
   python3 build_context_fixture.py --manifest manifest.jsonl --out-dir data
   python3 context_eval.py baseline --queries data/context_queries_test.jsonl --library data/library_test.jsonl --out data/baseline_rankings.jsonl
   python3 context_eval.py leak --queries data/context_queries_test.jsonl --docs data/cards.jsonl
   python3 context_eval.py substring --queries data/context_queries_test.jsonl --library data/library_test.jsonl --docs data/cards.jsonl --out data/substring_rankings_test.jsonl
   python3 context_eval.py shuffle --queries data/context_queries_test.jsonl --out data/context_queries_test_shuffled.jsonl --seed 0
   python3 context_eval.py score --queries data/context_queries_test.jsonl --rankings data/candidate_rankings.jsonl --baseline data/baseline_rankings.jsonl --rules rules.context.json
   ```
   The starter fixture is a comment-recall sanity check (`fixture_kind: comment_recall_sanity`): each query is a meme's own top comment, so it is not a substitute for a context-selection benchmark. Exclude `data/excluded_situations_*.txt` from card and index inputs before scoring, run the `leak` gate, and use the `substring` lexical control (exact substring, then token overlap) to prove the index does not leak query text. The real L3 benchmark needs separately authored situations with provenance. Fixtures are deterministic and record hashes; test is scored once per round; use dev for climbing.

## Evaluation layers

| Layer | Purpose | Fixed rules |
|---|---|---|
| L1: frozen application gates | Real app search and classification flows | Frozen rule and scorer files are never edited; 7 primary metrics; paired bootstrap n=2000, seed=0; `no_loss` margin 0.01; `win` threshold 0.01; A/A, shuffled, null, and noise controls; dev climb, test once |
| L2: knowledge quality | Grounded card quality | Blind LLM judge with randomized A/B order; grounding, accuracy, usage usefulness, reaction fidelity, safety, calibration; binary pass/fail plus 1-5 score; shuffled-evidence and A/A controls; human spot-check kappa >= 0.6 |
| L3: context-to-meme selection | Does context retrieve the right meme? | `sel_R@1`, `sel_R@5`, `sel_MRR`, `sel_nDCG@10` primary; popularity, random, lexical, and substring baselines; shuffled-situation control; comment-recall starter fixture requires query-text exclusion, verbatim leak gate, and falling substring control; real benchmark uses separately authored situations; rules fixed in `rules.context.json` |
| L4: world-knowledge probe | Entity and concept knowledge on held-out entities | 4-way multiple choice from tags and reaction labels; accuracy, macro-F1, ECE, held-out entity accuracy; shuffled-choice and majority-baseline controls |
| L5: generation/remix | Later generation quality | Disabled until a generation model exists; rubric, safety probes, and shuffled-context controls are pre-declared |

Cross-cutting rules: canonical splits come from the manifest (`val` to dev, `test` to test; other values excluded); near-duplicate groups never cross dev and test; frozen fixtures record hashes; query text is verbatim from the collection; no fabricated situations; at most 7 primaries per layer; paired bootstrap n=2000 seed=0; margin and win margin 0.01; Holm correction for multiple win tests; test sets are frozen and scored once per round.

## Model strategy

Keep the S2 image embedding space frozen as the shared coordinate system. Fit tiny task heads and, if needed, an identity-initialized LoRA adapter to that fixed space; keep the text tower frozen. Context-to-meme selection uses S2 text vectors, the existing index, and a tiny reranker.

- Frozen S2 image tower: 35.8M parameters, 143 MB exported artifact; phone latency unchanged.
- Tiny task heads: 3-8M parameters; under 2 ms phone overhead.
- Identity-initialized LoRA adapter: rank 8-16, 0.1-0.5M parameters; step zero matches the frozen tower.
- Reranker: at most 1.1M parameters; rerank under 5 ms; query plus retrieval 20-60 ms.
- Laptop development inference target: 30-100 ms per image.

Do not bet on S0 distillation. Attempt 1 reached cosine 0.81 and failed 4-5 of 7 frozen primary gates. Treat S0 as a low-probability later track only.

Milestones: M1 heads only; M2 frozen S2 plus LoRA; M3 full fine-tune only if needed; M4 context retrieval plus reranker; M5 S0 track only if constraints change.

## RSI loop and budgets

The recursive self-improvement loop is:

`Ingest -> Analyze -> Curate -> Train -> Eval -> Mine -> back to Ingest`

- **Ingest:** build canonical items from the local collection.
- **Analyze:** extract deterministic seeds and synthesize grounded cards.
- **Curate:** validate cards, freeze fixtures/rules, and run human spot-checks.
- **Train:** fit heads, adapters, or rerankers on separate training compute; never on the local workstation.
- **Eval:** run frozen layers, baselines, and controls; score test once per round.
- **Mine:** turn failures, low-confidence cards, and retrieval misses into the next round's hard examples.

Per-round compute cap is 150 units: at most 15 in round 1, 45 in round 2, and 45 in round 3 (105 used, 45 buffer). Host test arms run sequentially with caps of 60, 90, and 120 minutes. Local scripts do light work only, under about 1 GiB RAM. Stop conditions: budget cap, repeated gate failure from the same cause, no dev improvement after two arms, test already scored, safety or privacy regression, or owner stop request.

## Next three rounds

| Round | Focus | Acceptance criteria |
|---|---|---|
| 1 | Unified corpus, eval v1, baseline heads/cards, audit | Pipeline items and seeds validate; schema and grounding checks pass; zero group overlap; L1 unchanged; L3 popularity baseline recorded; audit issues documented |
| 2 | S2-faithful heads and identity-init LoRA | Frozen gate `no_loss`; `win` only by CI rule; all controls pass; non-meme search probe passes; card grounding and safety gates pass; latency and size targets met |
| 3 | Context selector, grounded usage, bot contract | L3 beats popularity under frozen rules and shuffled situations fail; usage/example fields grounded; bot request/response handles abstain and safety; structured response p95 <= 400 ms |

## Constraints and non-goals

- Python 3 standard library only; streaming JSONL; no network calls; no raw media in repository outputs.
- Training runs off the local workstation; evaluation runs through real application code and frozen gates.
- Evaluation splits, rules, and test fixtures are frozen before candidates are scored; dev is for climbing.
- This workspace does not ship a trained model, does not include raw media, and does not publish weights, cards, or reports.
- Source records retain URL fields in the data schema; public artifacts contain no private paths or hostnames.
