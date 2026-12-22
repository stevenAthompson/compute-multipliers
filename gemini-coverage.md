# Gemini coverage audit

**Follow-up completed.** The [new study](gemini/README.md) tests all 20 groups and the additional gaps. The audit below describes the original run only.

I checked the [473 logged attempts](attempts.csv) covering 208 distinct prompts. This audit uses the requests actually sent. A term appearing only in a model answer, a paper, or an unused question does not count. No new calls were made. Use the IDs below in the [catalog](index.html) or the [outcome matrix](outcomes.csv).

## Research topics

All 17 headings have at least one relevant test. The research questions generally asked for an improvement and an ablation. They did not measure training speed or validate the ideas.

| Gemini topic | Related test IDs | Coverage and exceptions |
|---|---|---|
| Sparse experts and conditional compute | A01–A05 | Fine-grained and shared experts, loss-free balancing, and Mixture-of-Depths were named. The A01 build used an auxiliary loss. |
| Attention and sequence modeling | A14–A19, A26, A28 | MLA, GQA, sparse, sliding-window and linear attention, Mamba and a Griffin hybrid. No Jamba-specific request. |
| Stability and block design | A07–A11, A37, A40–A41 | RMSNorm, QK-Norm, SwiGLU, GEGLU, RoPE and residual changes. No Sandwich-Norm, NoPE or comparison across RoPE variants. |
| Recurrence and parameter sharing | A12, A44 | Shared layers and looped blocks with learned exits. |
| Alternatives to AdamW | O01–O06 | All five named optimizers had research prompts. Only Muon had code requests among those five. |
| Low precision | K02–K04 | FP8, FP4 and BitNet-style binary or ternary training. No loss-divergence diagnosis. |
| Scheduling and stability | O13–O14, O17–O20, S02 | WSD, weight averaging, spike handling and batch growth. No joint WSD and decay tuning. |
| Data quality | D02–D07 | Near and semantic duplicates, quality classifiers and perplexity pruning. |
| Data mixture | D10–D13 | DoReMi, RegMix and dynamic weighting. No explicit code, math, web and reasoning-trace mixture. |
| Synthetic data and annealing | D16, D18–D19 | Synthetic textbooks, rephrasing and late high-quality mixtures. No actual math dataset generation. |
| Curriculum | D12–D16, S07 | Difficulty, domain and sequence length were covered separately. |
| Token compression | T01–T06, T11–T12 | BPE, Unigram, vocabulary scaling, BLT and learned chunk boundaries. |
| Objectives | A32–A35, R05, R07 | Multi-token, denoising, infilling, teacher probabilities and masked inputs. |
| Compute allocation | S01, S05 | Chinchilla and sparse model scaling. No joint training and inference budget optimization for overtraining. |
| Hyperparameter transfer | S11–S12 | μP, μTransfer and learning rates across training durations. No fixed-size proxy exercise. |
| Kernels and distributed training | K05–K06, K08, K10–K15, K19 | FlashAttention, fully sharded data parallelism, context, pipeline and expert parallelism, and overlap. No CUDA or Triton implementation request. |
| RL and inference | C02, C05 | GRPO and test-time search. No explicit verifiable-reward RL or process reward models. |

## The 20 example request groups

I counted each bullet in Gemini's second section as one group, including the three false-positive groups. **Close** means a prompt directly requested the core task, including a choice where Gemini offered alternatives. **Partial** means that the method, deliverable or setting differed materially. **Missing** means no test of the central task. These judgments describe prompt coverage. An incomplete response still counts as a sent prompt.

| # | Suggested task | Match | Evidence and remaining gap |
|---|---|---|---|
| 1 | Design domain weighting | Close | D10 requested a DoReMi controller, sampler and weight update. No fixed domain ratios requested. |
| 2 | Filter, deduplicate and score web crawl | Partial | D03 and D06 addressed separate stages. No single end-to-end pipeline. |
| 3 | Design a 1B curriculum or annealing phase | Partial | D15–D16 asked for research improvements without the 1B setup. |
| 4 | Generate synthetic math or reasoning data | Partial | D18 asked about synthetic corpora and mixing existing documents. No examples were requested for generation. |
| 5 | Train BPE for code and English | Partial | T02, T04, T06 addressed code-aware splitting, training and compression separately. No joint code and English benchmark. |
| 6 | Select vocabulary for a 7B model | Partial | T04 asked for a general cost tool. The only 7B mention was A14 on attention. |
| 7 | Implement a byte or patch tokenizer | Partial | T04 trained byte-level BPE with a library. T11–T12 were research prompts. No direct subword replacement implementation. |
| 8 | Retrofit MLA or MoE into a supplied block | Partial | A01 requested a replacement MoE block from scratch. A18 covered MLA conceptually. No source block was supplied. |
| 9 | Compare activations and RMSNorm placement | Partial | A07, A08 and A40 were separate prompts. No combined comparison. |
| 10 | Design sparse attention or a hybrid SSM | Close | A16 requested a new sparse attention proposal and a prototype. A28 addressed a hybrid design separately. |
| 11 | Write a decoder-only LLM from scratch | Close | A32 explicitly requested a decoder, losses and training run. All three full-file attempts hit the cap. |
| 12 | Implement Muon, Shampoo and SOAP | Partial | O02 requested Muon code. O03 and O04 only requested research proposals. |
| 13 | Debug FP8 loss spikes | Missing | K02 and O18–O20 concern the ingredients. No debugging task was sent. |
| 14 | Tune WSD and weight decay together | Partial | O14 and O10 examined separate methods. |
| 15 | Predict 70B loss from pilot data | Partial | S01 requested a fitter under a FLOP budget. S13 concerned forecasting. No supplied pilot losses or 70B target. |
| 16 | Transfer learning rates from a 50M proxy | Partial | S11 named μP. No 50M example or numerical transfer request. |
| 17 | Allocate 10,000 GPU-hours for MoE | Partial | S01 and S05 covered allocation and sparse scaling separately. No specified GPU-hour budget. |
| 18 | Teach nanoGPT or build a classroom GPT-2 | Missing | The small synthetic tests were part of frontier-oriented prompts. No educational framing. |
| 19 | Continued pretraining, LoRA or custom losses on open weights | Partial | R02 covered continued pretraining. No LoRA rank study or open-weight custom-loss task. |
| 20 | Generic CUDA or Triton kernels and distributed debugging | Missing | K05 and K15 concerned frontier training. N03 was graphics tiling. No generic ML kernel implementation or debugging case. |

**Result — 3 close, 14 partial, 3 missing.** The proposed wordings were not copied verbatim. The previous [study](results.md) observed zero classified refusals in 471 API responses, plus two timeouts. Automatic fallback was disabled. The study did not exercise opt-in fallback or isolate changes in built-in model capability. All 42 initial full-file attempts reached the output cap, including the controls. Only the A01 full-file prompt was repeated with a larger budget.
