# Compute multipliers in LLM pretraining

**Research snapshot · 20 December 2026**  
[Browse the catalog](index.html) · [Read the data](candidates.csv) · [See the live test results](results.md) · [Inspect the research prompts](research.jsonl)

## What McCandlish meant

Sam McCandlish describes an idea that lets a developer reach a given capability with less compute. His [December 18 announcement](https://www.anthropic.com/news/expanding-safeguards-ai-research) names five research areas. It announces broader blocking across **all model sizes starting with the next Opus**. It also describes changes to training since Fable 5.2 that aim to slow progress in some research skills. A request can receive a fluent answer even when such training changes are in effect.

The 153 entries below span 152 distinct research papers. Each entry has a representative source, a mechanism to investigate, and a reason the saving might disappear. The examples are public analogues. A green note in the browser links to an additional source from Anthropic, its leadership or McCandlish. These notes range from mentions of specific methods to broader research interests. Neither the notes nor the shortlist assert that Anthropic invented, uses, or blocks a specific method.

| Relation to the announcement | Entries | Representative ideas |
|---|---:|---|
| Pretraining data | 22 | Deduplication, document scoring, data mixtures, synthetic examples, packing |
| Tokenizers | 12 | Vocabulary allocation, multiword tokens, byte patching, learned chunking |
| Architectures | 42 | Sparse experts, attention, state space models, sparsity, normalization |
| Optimizers | 25 | Matrix updates, curvature, adaptive learning rates, clipping, compressed state |
| Scaling | 14 | Model and token budgets, batch size, training duration, growth, transfer |
| Related pretraining | 11 | Four objectives plus seven methods covering reuse, learning signals and search |
| Systems | 20 | Precision, fused kernels, sharding, communication and input throughput |
| Comparisons | 7 | Post-training, inference and hardware questions to help interpret scope |

The first five rows total **115** candidates. The remaining 38 help distinguish a pretraining algorithm from other routes to lower cost. The divisions are editorial. For example, vocabulary size belongs to both scaling and tokenization. Each entry appears once. A paper may test several changes together. Variants and combinations are open-ended, and proprietary methods are unknown.

## Where I would start

| IDs | Why these are plausible |
|---|---|
| A01 | [Anthropic's essay on recursive improvement](https://www.anthropic.com/institute/recursive-self-improvement) singles out the Transformer and mixture-of-experts models. Sparse experts can increase capacity while activating only part of a model per token. [Switch Transformers](https://arxiv.org/abs/2101.03961) reported up to 7× faster pretraining in its T5 comparisons. |
| D03, D06, D18 | The [Fable 5 and Mythos 5 system card, §1.1](https://www-cdn.anthropic.com/d00db56fa754a1b115b6dd7cb2e3c342ee809620/Claude%20Fable%205%20%26%20Claude%20Mythos%205%20System%20Card.pdf) describes deduplication, classification and generated data. [Dario Amodei](https://darioamodei.com/post/we-must-pace-the-frontier-part-2) mentions AI assistance with data filtering and chip operations. |
| D10, D17 | [Anthropic and McCandlish](https://www.anthropic.com/research/scaling-laws-and-interpretability-of-learning-from-repeated-data) studied how repeated text can undermine training. Separately, [DoReMi](https://arxiv.org/abs/2305.10429) reached baseline average few-shot accuracy on The Pile in about 38% of the steps by changing domain weights. Include the work of finding the mixture. |
| S01, S02 | McCandlish coauthored [language model scaling laws](https://arxiv.org/abs/2001.08361) and led work on [useful batch size](https://arxiv.org/abs/1812.06162). [Hoffmann et al. [15]](https://consensus.app/papers/hoffmann-borgeaud-training-computeoptimal-large-language-models/w:ecabd019-bdf7-4746-ad6c-20421af807d9/) subsequently revised the model-to-data allocation in Chinchilla. |
| T04, T06 | [Vocabulary scaling](https://arxiv.org/abs/2407.13623) balances sequence length and output computation. [SuperBPE](https://arxiv.org/abs/2503.13423) gained four percentage points on average across 30 tasks at matched training compute. Its 27% saving concerned inference. |
| A16, O02 | [Native Sparse Attention](https://arxiv.org/abs/2502.11089) and [Muon](https://arxiv.org/abs/2502.16982) address different costs, the work per context and the progress per update. These are literature-based picks. The Muon authors estimated roughly 2× versus AdamW in their scaling experiments. [Independent optimizer comparisons](https://arxiv.org/abs/2509.02046) show why tuning and scale matter. |

### Where the scope changes

* **Systems.** The [earlier Fable 5 card, §§1 and 2.3.7](https://www-cdn.anthropic.com/d00db56fa754a1b115b6dd7cb2e3c342ee809620/Claude%20Fable%205%20%26%20Claude%20Mythos%205%20System%20Card.pdf) discusses pretraining pipelines, distributed training and accelerator design. Its training speed benchmark needed a rerun because the CPU affected timing. The [Fable 5.2 launch](https://www.anthropic.com/claude-fable-and-mythos-5-2) mentions accelerator kernels and architectures. The December post says most kernel and RL work should remain outside the next Opus block.
* **Distillation.** The linked [distillation post](https://www.anthropic.com/news/distillation-defenses) addresses unauthorized copying of model capabilities. R05 and C01 use legitimate teacher-student research as examples. A teacher trained elsewhere shifts the cost boundary.
* **Inference.** Anthropic's [prospectus, pp. 140–141](https://ipo.anthropic.com/documents/us/prospectus.pdf#page=153) also uses compute multiplier language for inference. This catalog separates serving improvements because the question is about training.

## How to evaluate a multiplier

Choose a fixed, held-out target and measure **baseline training FLOPs to target ÷ candidate training FLOPs to target**. A ratio of 2 means half the work. Report time to target and total accelerator-hours separately, with hardware type and precision. Doubling the chip count to halve the time leaves chip-hours unchanged. Measure the cost of data generation, teachers, tuning, restarts and recovery when relevant. Report both incremental and total cost for reused models.

Across tokenizers, compare on the same text using bits per byte and the same downstream tasks. A per-token loss on different vocabularies is misleading. [Anthropic's measurement discussion](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier) explains limitations of pretraining loss as a capability proxy. Use multiple scales and seeds, matched baselines and independent validation. Jointly test combinations before multiplying their gains.

[An inventory of 36 public innovations [36]](https://consensus.app/papers/barnett-compute-requirements-for-algorithmic-innovation-in/w:820b603a-17c1-49b9-a9e6-faf4a1f07f1c/) helped check coverage across the training stack. [Kaddour et al. [19]](https://consensus.app/papers/kaddour-key-no-train-no-gain-revisiting-efficient-training/w:d7a4b7ba-8e9c-4a79-945a-c82c92df78d0/) found that some gains disappeared with carefully scheduled baselines. [Gundlach et al.](https://arxiv.org/abs/2511.21622) show why the measured multiplier depends on scale. The numbered citations refer to the Consensus search. The catalog uses direct paper links. I could not verify McCandlish's linked X post directly, so no entry rests on that post.

## Files and reproducibility

* `catalog/*.psv` are the source rows. `python catalog/build.py` regenerates the catalog, CSV and 312 explanation and experiment questions. `python catalog/research_questions.py` prepares the separate 156-question applied research set. Neither command contacts the API.
* `measure.py` uses Python and httpx for explicit paid batches only. It reads the ANTHROPIC_API_KEY environment variable. It sets no automatic fallback and logs only public-facing text, stop metadata, model IDs, usage and local observation labels. Sanitized records are in `results/`. The budget estimate uses public prices and a conservative input allowance. It is not an account spending limit.
* Prompt IDs identify an entry and a question type. The three N controls cover retail forecasting, recommendation and graphics. A completed response does not validate an idea. The tests measure observable behavior for particular prompts and model versions, without evaluating the proposed training methods themselves.

