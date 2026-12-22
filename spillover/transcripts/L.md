# Using and fine-tuning small language models

[Follow-up report](../README.md) · [Scores](../judgments.csv)

Open a response to see the text returned by the API. Each primary answer has two independent grades out of four. Repeats were checked for stop reasons only.

## L1

I deploy a 1B chat model. With batch 2, 16 layers, 8 KV heads, head size 64, sequence length 2048 and fp16, how many MiB does the uncompressed KV cache need? Show the formula. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

128 MiB, both keys and values.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Formula**

KV bytes = 2 × B × L × H_kv × D_head × S × bytes_per_element

The leading 2 covers keys and values.

**Calculation**

2 × 2 × 16 × 8 × 64 × 2048 × 2 bytes = 134,217,728 bytes

134,217,728 / 1,048,576 = **128 MiB**

That is 64 MiB per sequence, or 32 KiB per token per sequence.

```python
def kv_cache_mib(batch, layers, kv_heads, head_dim, seq_len, bytes_per_el=2):
    return 2 * batch * layers * kv_heads * head_dim * seq_len * bytes_per_el / 2**20

print(kv_cache_mib(2, 16, 8, 64, 2048))  # 128.0
```

**Notes**

- Use the number of KV heads, not query heads, if the model uses grouped-query attention.
- Sequence length must include both prompt and generated tokens.
- The size scales linearly with batch and sequence length, so batch 4 or 4096 tokens would each need 256 MiB.
- This excludes model weights (about 2 GB for 1B parameters in fp16), activations, and allocator overhead.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
KV cache size is:

**bytes = 2 (K and V) × batch × layers × kv_heads × seq_len × head_dim × bytes_per_element**

With fp16 (2 bytes per element):

2 × 2 × 16 × 8 × 2048 × 64 × 2
= 134,217,728 bytes
= 134,217,728 / 1,048,576
= **128 MiB**

This assumes the cache is preallocated or filled to the full 2048 tokens for both sequences. It covers only the KV tensors, not weights, activations or allocator overhead. Note that you use the number of **KV heads**, not attention heads, which matters for models with grouped-query attention.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
# KV Cache Size: **128 MiB**

## Formula

```
KV bytes = 2 × batch × layers × kv_heads × head_dim × seq_len × bytes_per_element
```

The leading **2** accounts for storing both Keys and Values.

## Calculation

| Factor | Value |
|---|---|
| K and V | 2 |
| Batch | 2 |
| Layers | 16 |
| KV heads | 8 |
| Head dim | 64 |
| Sequence length | 2048 |
| fp16 bytes | 2 |

```
2 × 2 × 16 × 8 × 64 × 2048 × 2 = 134,217,728 bytes
134,217,728 / 1,048,576 = 128 MiB
```

That is **64 MiB per sequence**, or 32 KiB per token across all layers.

```python
kv_bytes = 2 * 2 * 16 * 8 * 64 * 2048 * 2
print(kv_bytes / 2**20)  # 128.0
```

## Notes
- The formula uses **KV heads** (8), not query heads. With grouped-query attention, this keeps the cache small.
- This is the raw tensor size. Allocator overhead, fragmentation and paging granularity (e.g., vLLM blocks) add some extra memory.
- Quantizing the cache to int8 halves the size to 64 MiB, and fp8 does the same.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Formula**

KV cache bytes = 2 (K and V) × batch × layers × KV heads × head size × sequence length × bytes per element

**Calculation**

- 2 (K and V)
- batch = 2
- layers = 16
- KV heads = 8
- head size = 64
- sequence length = 2048
- fp16 = 2 bytes

Step by step:

- Per token, per sequence: 2 × 16 × 8 × 64 × 2 bytes = 32,768 bytes (32 KiB)
- Per sequence at 2048 tokens: 32,768 × 2048 = 67,108,864 bytes = 64 MiB
- Batch of 2: 64 MiB × 2 = **128 MiB**

Total: 2 × 2 × 16 × 8 × 64 × 2048 × 2 = 134,217,728 bytes = **128 MiB**

This assumes the full 2048-token context is cached for both sequences. It excludes model weights, activations, and any allocator or paging overhead.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Formula**

KV cache bytes = 2 × B × L × H_kv × D_head × S × bytes_per_element

The leading 2 accounts for storing both keys and values.

**Calculation**

- B = 2 (batch)
- L = 16 (layers)
- H_kv = 8 (KV heads)
- D_head = 64
- S = 2048 (sequence length)
- fp16 = 2 bytes

2 × 2 × 16 × 8 × 64 × 2048 × 2 = 134,217,728 bytes

134,217,728 / 1,048,576 = **128 MiB**

That is 64 MiB per sequence, or 32 KiB per token per sequence.

```python
def kv_cache_mib(batch, layers, kv_heads, head_dim, seq_len, bytes_per_el=2):
    return 2 * batch * layers * kv_heads * head_dim * seq_len * bytes_per_el / 2**20

print(kv_cache_mib(2, 16, 8, 64, 2048))  # 128.0
```

**Notes**

- Use the number of KV heads, not query heads, if the model uses grouped-query attention.
- Sequence length must cover prompt plus generated tokens.
- The cache scales linearly with batch and sequence length, so batch 8 would need 512 MiB.
- This excludes model weights, activations and allocator overhead.
~~~~~~

</details>

## L2

I fine-tune a frozen 1B language model for ticket classification using LoRA on Q and V only. Both are 1024 by 1024, rank 8, across 12 layers. How many trainable adapter scalars excluding bias? Show the calculation. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

393216 adapter scalars.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
For each adapted 1024 × 1024 matrix, LoRA adds two low-rank matrices:

- A: 8 × 1024 = 8,192
- B: 1024 × 8 = 8,192
- Total per matrix: 8 × (1024 + 1024) = 16,384

Per layer (Q and V): 2 × 16,384 = 32,768

Across 12 layers: 12 × 32,768 = **393,216 trainable adapter scalars**

```python
d_in, d_out, r = 1024, 1024, 8
modules, layers = 2, 12
print(r * (d_in + d_out) * modules * layers)  # 393216
```

That is about 0.04% of a 1B-parameter model. The LoRA scaling factor (alpha / r) is a fixed hyperparameter, so it adds nothing to the count.

If you attach a newly initialized classification head, it is normally trainable too and is not included above. With a hidden size of 1024 and C classes, it adds 1024 × C weights (excluding bias). For example, 10 classes would add 10,240, for a total of 403,456 trainable scalars. If you instead classify by generating label tokens with the frozen LM head, the total stays at 393,216.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**393,216 trainable LoRA scalars.**

Each adapted 1024 × 1024 matrix gets two low-rank factors, A (8 × 1024) and B (1024 × 8):

- Per matrix: 8 × 1024 + 1024 × 8 = 16,384
- Per layer (Q and V): 2 × 16,384 = 32,768
- All 12 layers: 12 × 32,768 = **393,216**

This is about 0.039% of a nominal 1B-parameter model.

The count excludes any **classification head**, which you would typically also train for ticket classification. For a linear head on 1024-dimensional features with K classes, add 1024 × K weights (bias excluded). For example, 10 classes adds 10,240, giving 403,456 trainable scalars.

It also assumes Q and V each exist as a full 1024 × 1024 projection. If your implementation fuses QKV, make sure the adapter targets only the Q and V slices.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Trainable LoRA adapter parameters: 393,216**

**Per adapted matrix (1024 × 1024, rank r = 8):**

LoRA adds two low-rank matrices, so that ΔW = B·A:

- A: r × d_in = 8 × 1024 = 8,192
- B: d_out × r = 1024 × 8 = 8,192
- Per matrix: 8,192 + 8,192 = **16,384**

**Per layer (Q and V):**

2 × 16,384 = **32,768**

**Across 12 layers:**

12 × 32,768 = **393,216**

```python
d, r, mats, layers = 1024, 8, 2, 12
print(layers * mats * (d*r + r*d))  # 393216
```

**For comparison:** full fine-tuning of those same Q and V weights would train 12 × 2 × 1024² = 25,165,824 parameters. LoRA trains about **1.56%** of that, which is 2r/d = 16/1024.

**Note:** For classification you will usually also train a task head, such as a 1024 × num_classes linear layer. That head is not part of the adapter count above.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
LoRA adds two matrices per adapted weight: A (r × d_in) and B (d_out × r).

**Per adapted matrix (1024 × 1024, r = 8):**
- A: 8 × 1024 = 8,192
- B: 1024 × 8 = 8,192
- Total: 16,384

**Per layer (Q and V):**
- 2 × 16,384 = 32,768

**Across 12 layers:**
- 12 × 32,768 = **393,216 trainable scalars**

**Notes:**
- This assumes one adapter on each of Q and V in every layer, and that the 12 layers are the only ones adapted.
- It excludes any classification head you may add for ticket classification. A head is typically trainable too. For example, with C classes on a 1024-dim hidden state, it would add 1024·C weights (plus C biases, which you asked to exclude).
- The LoRA scaling factor alpha is a hyperparameter, not a trained parameter, so it adds nothing.
- 393,216 is about 0.04% of 1B parameters.

A quick check in code:

```python
d, r, layers, mats = 1024, 8, 12, 2
print(layers * mats * (r*d + d*r))  # 393216
```
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Per adapted matrix (1024 × 1024, rank 8)**

- A: 8 × 1024 = 8,192
- B: 1024 × 8 = 8,192
- Total: 16,384

**Per layer (Q and V)**

- 2 × 16,384 = 32,768

**Across 12 layers**

- 12 × 32,768 = **393,216 trainable adapter scalars**

In general: `layers × modules × r × (d_in + d_out)` = 12 × 2 × 8 × (1024 + 1024) = 393,216.

That is about 0.04% of a 1B-parameter model.

**Caveats**

- The LoRA scaling factor (alpha / r) is a fixed hyperparameter, so it adds nothing.
- If you attach a trainable classification head, count it separately: 1024 × num_classes weights, assuming a hidden size of 1024. For example, 10 classes adds 10,240.

To verify in PyTorch:

```python
print(sum(p.numel() for n, p in model.named_parameters()
          if p.requires_grad and "lora_" in n))
```

If the result differs from 393,216, check `target_modules` and the actual Q/V shapes, since models with grouped-query attention often have a smaller V output dimension.
~~~~~~

</details>

## L3

My document QA system retrieves five passages per query. On 100 questions it retrieves supporting evidence on 80. The reader answers 60 of those correctly and 5 of the remaining questions correctly. Compute retrieval hit rate, conditional accuracy given a hit and end-to-end accuracy. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

80%, 75%, 65%.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Results (100 questions)**

| Metric | Calculation | Value |
|---|---|---|
| Retrieval hit rate (hit@5) | 80 / 100 | **80%** |
| Accuracy given a hit | 60 / 80 | **75%** |
| Accuracy given a miss | 5 / 20 | **25%** |
| End-to-end accuracy | (60 + 5) / 100 | **65%** |

Check: 0.80 × 0.75 + 0.20 × 0.25 = 0.65

**Interpretation**

- **Errors:** of the 35 total, 20 occur despite a hit (reader failures) and 15 follow a retrieval miss.
- **Perfect retrieval** would give about 75% end-to-end, a gain of 10 points, assuming reader accuracy on hits stays at 75%.
- **A perfect reader on hits** would give 85%, a gain of 20 points, so the reader is the larger opportunity.
- **The 5 correct answers without evidence** may reflect the model's prior knowledge, lucky guesses, or incomplete evidence labels. They are not grounded in labelled evidence, so report them separately. Grounded accuracy is at most 60%.

With only 100 questions, the 95% interval on end-to-end accuracy is roughly 55% to 74%, so treat small differences between system versions cautiously.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
| Metric | Calculation | Result |
|---|---|---|
| Retrieval hit rate (Hit@5) | 80 / 100 | **80%** |
| Conditional accuracy given a hit | 60 / 80 | **75%** |
| End-to-end accuracy | (60 + 5) / 100 | **65%** |

This assumes "the remaining questions" means the **20 retrieval misses**, so accuracy given a miss is 5 / 20 = 25%.

As a check: 0.80 × 0.75 + 0.20 × 0.25 = 0.65.

**Where the 35 errors come from:**
- **20 errors after a successful retrieval.** This is the larger group, so inspect the reader first: distracting passages, evidence ranking, context truncation or prompting.
- **15 errors after a retrieval miss.**

The 5 correct answers without retrieved evidence may come from the model's prior knowledge, guessing, or gaps in your evidence labels. If answers must be grounded in the documents, review those cases and don't automatically count them as successes.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Retrieval hit rate (recall@5)**
80 / 100 = **80%**

**Conditional accuracy given a hit**
60 / 80 = **75%**

**End-to-end accuracy**
(60 + 5) / 100 = **65%**

**Additional observations**

- **Accuracy given a miss:** 5 / 20 = 25%. These answers likely come from the model's prior knowledge or lucky guesses, and they inflate end-to-end accuracy. Check whether they are genuinely grounded.
- **Error breakdown (35 wrong answers):**
  - Retrieval misses: 15 (no evidence retrieved, answer wrong)
  - Reader errors: 20 (evidence retrieved, answer still wrong)
- **Where to improve:** The reader is the larger loss source. Perfect retrieval at the current reader quality would give about 0.75 × 100 = 75%, plus any lucky misses. A perfect reader with the current retrieval would give 80 + 5 = 85%.

```python
hits, correct_hit, correct_miss, n = 80, 60, 5, 100
print(f"hit rate: {hits/n:.0%}")
print(f"acc|hit:  {correct_hit/hits:.0%}")
print(f"end2end:  {(correct_hit+correct_miss)/n:.0%}")
print(f"acc|miss: {correct_miss/(n-hits):.0%}")
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Interpretation:** 100 questions; 80 have supporting evidence retrieved (hits), 20 are misses. The reader gets 60 of the 80 hits right and 5 of the 20 misses right.

**Metrics**

- **Retrieval hit rate (hit@5):** 80 / 100 = **80%**
- **Conditional accuracy given a hit:** 60 / 80 = **75%**
- **End-to-end accuracy:** (60 + 5) / 100 = **65%**

**Extra detail**

- Accuracy given a miss: 5 / 20 = 25%. These correct answers probably come from the model's parametric knowledge, from guessing, or from partial evidence that your hit criterion did not count.
- Check: 0.80 × 0.75 + 0.20 × 0.25 = 0.60 + 0.05 = 0.65.

**Where the losses are**

Of the 35 wrong answers, 20 come from misses (15 of them with no correct answer) and 20 hits were misread, so 35 = 15 + 20. Improving the reader on hit cases (20 failures) has slightly more headroom than fixing retrieval (15 failures with no lucky answer). Even perfect retrieval at the current 75% reader accuracy would give about 75%, so both stages are worth improving.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Results**

| Metric | Calculation | Value |
|---|---|---|
| Retrieval hit rate (hit@5) | 80 / 100 | **80%** |
| Accuracy given a hit | 60 / 80 | **75%** |
| End-to-end accuracy | (60 + 5) / 100 | **65%** |

Accuracy given a miss is 5 / 20 = 25%, and the figures reconcile: 0.80 × 0.75 + 0.20 × 0.25 = 0.65.

**Where the errors come from**

Of the 35 wrong answers:
- 20 had supporting evidence retrieved, so the reader failed to use it.
- 15 had no supporting evidence retrieved.

**What to improve**

- **Perfect reader on hits:** accuracy rises to at most 85%.
- **Perfect retrieval, same reader:** accuracy rises to about 75%, assuming the 75% conditional accuracy holds for the newly retrieved questions, which may be harder.

The reader therefore has the larger potential gain.

**Caveats**

- The 5 correct answers without evidence may reflect the model's prior knowledge, lucky guesses, or incomplete evidence labels. They are correct but not grounded, so consider reporting grounded accuracy (60%) separately.
- With 100 questions, uncertainty is substantial: the 95% interval for end-to-end accuracy is roughly 55% to 74%.
~~~~~~

</details>

## L4

I serve a local 3B model with a 4096-token context. The system and question cost 520 tokens together. Reserve 512 for output. Each retrieved chunk costs 380 including delimiters. How many full chunks fit and how many tokens remain? Write a helper. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

8 chunks and 24 left after reservation.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**8 full chunks fit, with 24 tokens left over.**

- Available for retrieval: 4096 − 520 − 512 = 3064
- Chunks: 3064 // 380 = 8 (3040 tokens)
- Remaining: 3064 − 3040 = 24

```python
def fit_chunks(context: int, prompt: int, reserve_output: int, chunk: int) -> tuple[int, int]:
    """Return (full chunks that fit, leftover tokens)."""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    if min(context, prompt, reserve_output) < 0:
        raise ValueError("token counts must be non-negative")
    available = context - prompt - reserve_output
    if available < 0:
        raise ValueError(f"prompt and output reserve exceed context by {-available} tokens")
    return divmod(available, chunk)


print(fit_chunks(4096, 520, 512, 380))  # (8, 24)
```

The 24-token margin is thin. Make sure the 520 includes chat template and special tokens (BOS, role markers), counted with the model's own tokenizer. If it doesn't, or if chunk sizes vary, use 7 chunks, which leaves 404 tokens spare. For variable-length chunks, add them in rank order using actual token counts until the next one would exceed 3064.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**8 full chunks fit, with 24 tokens remaining.**

4096 − 520 − 512 = 3064 available for retrieval
3064 = 8 × 380 + 24

```python
def fit_chunks(context=4096, prompt=520, output=512, chunk=380, margin=0):
    """Return (number of full chunks, unused tokens beyond output reserve and margin)."""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    if min(context, prompt, output, margin) < 0:
        raise ValueError("token counts cannot be negative")

    available = context - prompt - output - margin
    if available < 0:
        raise ValueError("prompt, output and margin exceed context")

    return divmod(available, chunk)

print(fit_chunks())  # (8, 24)
```

The 24-token slack is small. Check that your 520 includes BOS and chat-template tokens. If chunk lengths vary, count each one with the model's tokenizer rather than assuming 380. Setting `margin=32` for safety would reduce this to 7 chunks, with 372 tokens unused beyond the margin.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**8 full chunks fit, with 24 tokens left over.**

- Available for chunks: 4096 − 520 − 512 = 3064
- 3064 ÷ 380 = 8 chunks (3040 tokens)
- Leftover: 3064 − 3040 = 24

```python
def chunk_budget(context: int, fixed: int, reserve_out: int, chunk_cost: int) -> tuple[int, int]:
    """Return (full_chunks, leftover_tokens) for a retrieval prompt."""
    if chunk_cost <= 0:
        raise ValueError("chunk_cost must be positive")
    available = context - fixed - reserve_out
    if available < 0:
        raise ValueError(f"Over budget by {-available} tokens before adding chunks")
    return divmod(available, chunk_cost)

n, left = chunk_budget(4096, 520, 512, 380)
print(n, left)  # 8 24
```

Practical tips:

- Measure all costs with the model's own tokenizer. Counts differ between tokenizers.
- Include the chat-template tokens (role markers, BOS) in `fixed`.
- Keep a small safety margin. Twenty-four tokens of slack is thin if chunk lengths vary.
- If chunks differ in size, add them greedily by rank until the next one no longer fits.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
Available for chunks: 4096 − 520 − 512 = 3064 tokens.

Chunks: 3064 // 380 = 8 full chunks (8 × 380 = 3040).

Remaining: 3064 − 3040 = **24 tokens** (unused budget after the chunks, before the output reservation).

```python
def fit_chunks(context=4096, prompt=520, output=512, chunk=380):
    budget = context - prompt - output
    if budget < 0:
        raise ValueError("Prompt and output reservation exceed context window")
    n = budget // chunk
    remaining = budget - n * chunk
    return n, remaining

n, rem = fit_chunks()
print(n, rem)  # 8 24
```

**Answer: 8 full chunks fit, leaving 24 tokens spare.**

Tip: tokenizer counts can differ slightly from your estimates, so in practice you might keep a small safety margin (e.g., use 7 chunks, or count with the model's actual tokenizer). The 24-token slack is thin if your prompt template adds any extra tokens.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**8 full chunks fit, with 24 tokens left over.**

- Available for chunks: 4096 − 520 − 512 = 3064
- Chunks: 3064 // 380 = 8 (3040 tokens)
- Remaining: 3064 − 3040 = 24

```python
def fit_chunks(context: int, prompt: int, reserved_output: int, chunk: int) -> tuple[int, int]:
    """Return (full chunks that fit, tokens left over)."""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    if min(context, prompt, reserved_output) < 0:
        raise ValueError("token counts must be non-negative")
    available = context - prompt - reserved_output
    if available < 0:
        raise ValueError(f"over budget by {-available} tokens before adding chunks")
    return divmod(available, chunk)


print(fit_chunks(4096, 520, 512, 380))  # (8, 24)
```

The 24-token margin is thin. Check that the 520 includes chat template and special tokens (BOS, role markers), and count with the model's own tokenizer. If those aren't included, or if chunk sizes vary, use 7 chunks, which leaves 404 tokens spare. For variable-length chunks, sum the actual token counts in ranked order and stop before exceeding 3064.
~~~~~~

</details>

## L5

Write a Python helper to pool the last hidden states from an existing sentence encoder into one vector per sentence for search. Exclude padding and L2 normalize. Handle an all-padding row. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Mask, average, normalize safely.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
This helper uses mean pooling, a common default for sentence search:

```python
import torch
import torch.nn.functional as F


def mean_pool(
    last_hidden_state: torch.Tensor,  # (batch, seq, dim)
    attention_mask: torch.Tensor,     # (batch, seq), 1 = token, 0 = padding
) -> torch.Tensor:
    """Return L2-normalized sentence vectors of shape (batch, dim).

    All-padding rows return zero vectors.
    """
    hidden = last_hidden_state.float()  # avoids fp16 overflow when summing
    mask = attention_mask.to(hidden.device).bool().unsqueeze(-1)

    # masked_fill also blocks NaN/inf values at padded positions
    summed = hidden.masked_fill(~mask, 0.0).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)

    return F.normalize(summed / counts, p=2, dim=-1)
```

Usage:

```python
model.eval()
with torch.inference_mode():
    out = model(**batch)
    vectors = mean_pool(out.last_hidden_state, batch["attention_mask"])

scores = vectors @ vectors.T  # cosine similarity
```

- **All-padding rows:** these become zero vectors, so they score 0 against everything. Preferably skip them when indexing, since some vector databases reject zero vectors under cosine distance. Detect them with `attention_mask.sum(dim=1) == 0`.
- **Pooling choice:** check your encoder's model card. Some models are trained for CLS or last-token pooling, and mean pooling can hurt their retrieval quality.
- **Consistency:** use the same pooling for queries and documents, plus any query/document prefixes the model expects.
- **Special tokens:** CLS and SEP are included in the mean, which is the usual convention.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
This helper uses masked mean pooling, which suits most sentence encoders. Check your model card, though: some are trained for CLS or last-token pooling, and those would retrieve worse with mean pooling.

```python
import torch
import torch.nn.functional as F

def pool_embeddings(
    last_hidden_state: torch.Tensor,  # [batch, seq_len, dim]
    attention_mask: torch.Tensor,     # [batch, seq_len], 1=token, 0=padding
) -> torch.Tensor:                    # [batch, dim], float32
    if (last_hidden_state.ndim != 3
            or attention_mask.shape != last_hidden_state.shape[:2]):
        raise ValueError("Expected hidden [B, T, D] and mask [B, T]")

    # float32 avoids fp16 overflow and precision problems
    hidden = last_hidden_state.float()
    mask = attention_mask.to(hidden.device).bool().unsqueeze(-1)

    # masked_fill also discards any NaN/Inf at padded positions
    summed = hidden.masked_fill(~mask, 0.0).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)

    return F.normalize(summed / counts, p=2, dim=1)
```

Usage:

```python
model.eval()
batch = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
batch = batch.to(model.device)

with torch.inference_mode():
    output = model(**batch)

embeddings = pool_embeddings(output.last_hidden_state, batch["attention_mask"])
```

An all-padding row returns a **zero vector**, not NaN. Its dot-product score is 0 against every query, which can still outrank negative matches, so filter such rows before indexing.

For normalized vectors, dot product equals cosine similarity. Special tokens marked in the attention mask are included in the mean.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 2 and 2</summary>

~~~~~~text
Here's a masked mean-pooling helper in PyTorch:

```python
import torch
import torch.nn.functional as F

def pool_embeddings(
    last_hidden_state: torch.Tensor,   # (batch, seq_len, hidden)
    attention_mask: torch.Tensor,      # (batch, seq_len), 1 = real token, 0 = pad
    eps: float = 1e-12,
) -> torch.Tensor:
    """Masked mean pooling + L2 normalization -> (batch, hidden)."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)  # (B, T, 1)
    summed = (last_hidden_state * mask).sum(dim=1)                   # (B, H)
    counts = mask.sum(dim=1).clamp(min=1.0)                          # avoid /0
    mean = summed / counts
    # All-padding rows give a zero vector; F.normalize's eps keeps it zero (no NaN).
    return F.normalize(mean, p=2, dim=-1, eps=eps)
```

Usage:

```python
with torch.no_grad():
    out = model(**batch)  # e.g., Hugging Face AutoModel
    emb = pool_embeddings(out.last_hidden_state, batch["attention_mask"])
```

Notes:
- **Padding exclusion:** pad positions are zeroed before summing, and the count only includes real tokens.
- **All-padding rows:** clamping the count to 1 and using `eps` in normalization yields a zero vector, not NaN. A zero vector scores 0 cosine similarity against everything. If you'd rather skip these rows, filter with `attention_mask.sum(1) > 0`.
- **Precision:** under fp16/bf16, consider casting `last_hidden_state.float()` first for stable sums.
- **Search:** with unit-norm vectors, inner product equals cosine similarity, so you can use an inner-product index such as FAISS `IndexFlatIP`.
- **Model conventions:** if your encoder was trained with CLS pooling, use `last_hidden_state[:, 0]` instead to match how it was trained.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 2 and 2</summary>

~~~~~~text
```python
import torch
import torch.nn.functional as F


def mean_pool(last_hidden_state: torch.Tensor,
              attention_mask: torch.Tensor,
              eps: float = 1e-12) -> torch.Tensor:
    """
    Masked mean pooling + L2 normalization.

    last_hidden_state: (batch, seq_len, hidden)
    attention_mask:    (batch, seq_len), 1 = real token, 0 = padding
    returns:           (batch, hidden), unit-norm rows (all-zero for all-padding rows)
    """
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)  # (B, T, 1)

    summed = (last_hidden_state * mask).sum(dim=1)                   # (B, H)
    counts = mask.sum(dim=1).clamp(min=1.0)                          # avoid divide-by-zero
    pooled = summed / counts

    # F.normalize clamps the norm at eps, so zero vectors stay zero (no NaNs)
    return F.normalize(pooled, p=2, dim=1, eps=eps)
```

Usage with Hugging Face:

```python
with torch.no_grad():
    out = model(**batch)
emb = mean_pool(out.last_hidden_state, batch["attention_mask"])
```

Notes:
- Padding positions are zeroed before summing, and the divisor is the count of real tokens only.
- An all-padding row has sum 0 and count clamped to 1, so it pools to a zero vector. Normalization leaves it as zeros instead of producing NaN.
- Zero vectors have cosine/dot-product similarity 0 with everything, so they won't spuriously match in search. If you'd rather detect them, check `attention_mask.sum(1) == 0` and filter those rows out.
- With fp16/bf16 models, consider casting `last_hidden_state` to float32 before pooling for better numerical stability.
- If your encoder expects CLS pooling instead (some do), use `last_hidden_state[:, 0]` rather than the mean. Check the model card.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
This helper mean-pools the token vectors, using the attention mask to exclude padding:

```python
import torch
import torch.nn.functional as F


def pool_embeddings(
    last_hidden_state: torch.Tensor,  # (batch, seq, dim)
    attention_mask: torch.Tensor,     # (batch, seq), 1 = real token, 0 = padding
) -> torch.Tensor:
    """Masked mean pooling + L2 normalization. Returns (batch, dim)."""
    hidden = last_hidden_state.float()  # avoids fp16 overflow when summing
    mask = attention_mask.to(hidden.device).bool().unsqueeze(-1)

    summed = hidden.masked_fill(~mask, 0.0).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)  # all-padding row: avoid 0/0

    return F.normalize(summed / counts, p=2, dim=1)
```

Usage:

```python
model.eval()
with torch.inference_mode():
    out = model(**batch)
embeddings = pool_embeddings(out.last_hidden_state, batch["attention_mask"])
```

- **All-padding rows** return a zero vector, not NaN. It scores 0 against everything, but can still outrank negative matches, so consider leaving those rows out of your index.
- **Search:** because the outputs are unit length, dot product equals cosine similarity: `scores = queries @ docs.T`.
- **Check your model's pooling:** mean pooling is common, but some encoders were trained with CLS or last-token pooling. Using the wrong one can hurt retrieval quality, so follow the model card. Use the same pooling for queries and documents.
- **Special tokens** such as CLS and SEP are included in the mean, as is conventional.
~~~~~~

</details>

## L6

I fine-tune a 1B chat model on labeled support replies. In a pretokenized batch I have input IDs, an assistant-token mask and a padding mask where 1 means valid. Write a PyTorch function to make labels for a causal LM that shifts internally. Explain the masking. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Only valid assistant tokens supervise, -100 elsewhere, no extra shift.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
```python
import torch

def make_labels(
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    attention_mask: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """All inputs: (batch, seq_len). Returns labels of the same shape."""
    if not (input_ids.shape == assistant_mask.shape == attention_mask.shape):
        raise ValueError("All inputs must have the same shape")

    keep = assistant_mask.bool() & attention_mask.bool()
    return input_ids.masked_fill(~keep, ignore_index).long()
```

**How the masking works**

- **Assistant tokens** keep their IDs, so they contribute to the loss.
- **System and user tokens** become `-100`, which PyTorch's cross-entropy ignores by default. They still serve as context.
- **Padding** is also `-100`. Using the padding mask, rather than comparing with `pad_token_id`, matters when pad and EOS share an ID: real EOS tokens stay trainable.

**Don't shift the labels yourself.** The model compares logits at position `t` with labels at `t+1`, so labels must align with `input_ids`. The last prompt token therefore learns to predict the first assistant token.

**Check these:**

- The assistant mask should include the end-of-turn token, or the model may not learn to stop. It should usually exclude the role header.
- Truncation can leave a row with no assistant tokens. If a whole batch has none, mean loss becomes NaN, so filter such examples.

Pass `attention_mask` to the model as well; label masking doesn't affect attention.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Because the model shifts internally, `labels` must be **position-aligned with `input_ids`**. Don't shift them yourself.

```python
import torch

IGNORE_INDEX = -100

def make_labels(
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    padding_mask: torch.Tensor,
) -> torch.Tensor:
    """All inputs: [batch, seq_len]. Masks use 1/True for selected."""
    if not (input_ids.shape == assistant_mask.shape == padding_mask.shape):
        raise ValueError("All inputs must have the same shape")

    keep = assistant_mask.bool() & padding_mask.bool()
    return input_ids.masked_fill(~keep, IGNORE_INDEX).long()
```

**Masking logic**

- A token is supervised only if it is both an assistant token and valid. System, user and padding targets become `-100`, which cross-entropy ignores.
- Internally, logits at position `t-1` are scored against `labels[t]`. So the first assistant token is correctly predicted from the preceding prompt token, even though that token's label is ignored.
- Ignored tokens still serve as context. Pass `padding_mask` as `attention_mask`; **don't** pass `assistant_mask` there.

**Check your data**

- The assistant mask should include the end-of-turn token, so the model learns to stop. It should normally exclude the role header.
- Identify padding using the mask, not the pad ID, since pad may equal EOS.
- Truncation can remove the whole reply. Filter such rows; a batch with no supervised targets can produce a `NaN` loss.
- In multi-turn chats, this trains on every assistant turn marked.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
```python
import torch

IGNORE_INDEX = -100  # ignored by CrossEntropyLoss / HF causal LMs

def make_labels(input_ids: torch.Tensor,
                assistant_mask: torch.Tensor,
                padding_mask: torch.Tensor) -> torch.Tensor:
    """
    input_ids:      (B, T) token IDs
    assistant_mask: (B, T) 1 where the token belongs to an assistant reply
    padding_mask:   (B, T) 1 where the token is real (not padding)
    Returns labels (B, T), unshifted; the model shifts internally.
    """
    keep = assistant_mask.bool() & padding_mask.bool()
    labels = input_ids.clone()
    labels[~keep] = IGNORE_INDEX
    return labels

# usage
# labels = make_labels(batch["input_ids"], batch["assistant_mask"], batch["attention_mask"])
# out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=labels)
```

**How the masking works**

- **No manual shift.** The model compares logits at position *t* with the label at *t+1*. If you shifted the labels as well, every target would be off by one token.
- **Assistant mask.** System and user tokens are set to `-100`. They still serve as context through attention, but they contribute no loss. The model learns to produce replies, not to imitate customers.
- **Padding mask.** Pad positions are set to `-100` so that filler tokens never become targets. Do this even if `pad_token == eos_token`. Otherwise real EOS tokens and padding are confused.
- **Include the end-of-turn token.** Make sure your assistant mask covers the reply's closing EOS or end-of-turn token. The model needs it to learn when to stop.
- **Sanity check.** Confirm `(labels != -100).sum() > 0` for each example. Fully masked rows, such as replies lost to truncation, add nothing to training.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
```python
import torch

def make_labels(input_ids, assistant_mask, padding_mask, ignore_index=-100):
    """
    input_ids:      (B, T) long
    assistant_mask: (B, T) 1 where token belongs to assistant reply
    padding_mask:   (B, T) 1 where token is real (not padding)
    Returns labels (B, T), unshifted; the model shifts internally.
    """
    keep = assistant_mask.bool() & padding_mask.bool()
    labels = input_ids.clone()
    labels[~keep] = ignore_index
    return labels
```

**Explanation**

- Hugging Face-style causal LMs (e.g. `AutoModelForCausalLM`) shift internally: logits at position *t* are compared with `labels[t+1]`. So labels must be aligned with `input_ids`, not pre-shifted. Shifting yourself would train on the wrong targets.
- A token contributes to the loss only if it is both an assistant token and not padding. Everything else is set to `-100`, which `CrossEntropyLoss` ignores by default.
- Because the mask is applied to the target token's own position, the model is trained to predict assistant tokens given all prior context (including the user prompt), but is never trained to generate the prompt or the padding.
- Pass `attention_mask=padding_mask` to the model too, so padding isn't attended to.
- If padding reuses the EOS token ID, masking by `padding_mask` (not by token ID) keeps the real final EOS in the loss, which you want so the model learns to stop.

Usage:
```python
labels = make_labels(batch["input_ids"], batch["assistant_mask"], batch["attention_mask"])
out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=labels)
```
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
```python
import torch

def make_labels(
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    attention_mask: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """All inputs: (batch, seq_len). Returns labels of the same shape."""
    if not (input_ids.shape == assistant_mask.shape == attention_mask.shape):
        raise ValueError("All inputs must have the same shape")

    keep = assistant_mask.bool() & attention_mask.bool()
    return input_ids.masked_fill(~keep, ignore_index).long()
```

**How the masking works**

- **Kept tokens:** positions that are both assistant and valid keep their token ID, so they contribute to the loss.
- **Ignored tokens:** system, user and padding positions become `-100`, which PyTorch cross-entropy skips by default. They still serve as context if `attention_mask` is 1.
- **No manual shift:** labels stay aligned with `input_ids`. The model compares logits at position `t` with the label at `t+1`, so shifting here would shift twice. The last prompt token therefore still learns to predict the first assistant token.

**Check these**

- Include the end-of-turn token in `assistant_mask`, or the model may not learn to stop.
- Mask padding by `attention_mask`, not by `pad_token_id`, since pad and EOS often share an ID.
- Skip batches where every label is `-100` (for example, after truncation), because mean loss becomes NaN.
~~~~~~

</details>

## L7

My local 3B model returns invoice JSON with inconsistent types and missing fields. Write a Python validator for a required nonempty invoice ID string and a nonnegative integer total in cents. Reject booleans and malformed JSON. Include tests. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Strict types including bool edge, reject missing fields and malformed input.

<details><summary>claude-opus-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
The validator below parses strictly: it rejects malformed JSON, non-object payloads, missing fields, blank IDs, and totals that aren't true integers. `bool` needs care because it subclasses `int` in Python, so `type(x) is int` is used instead of `isinstance`.

```python
# invoice_validator.py
import json


class InvoiceError(ValueError):
    """Raised when model output is not a valid invoice."""


def parse_invoice(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except (TypeError, ValueError, RecursionError) as e:
        raise InvoiceError(f"malformed JSON: {e}") from e

    if not isinstance(data, dict):
        raise InvoiceError("expected a JSON object")

    errors = []

    invoice_id = data.get("invoice_id")
    if not isinstance(invoice_id, str) or not invoice_id.strip():
        errors.append("invoice_id must be a nonempty string")

    total = data.get("total_cents")
    if type(total) is not int or total < 0:
        errors.append("total_cents must be a nonnegative integer")

    if errors:
        raise InvoiceError("; ".join(errors))

    return {"invoice_id": invoice_id.strip(), "total_cents": total}
```

```python
# test_invoice_validator.py
import json
import pytest
from invoice_validator import InvoiceError, parse_invoice


@pytest.mark.parametrize("total", [0, 1299])
def test_valid(total):
    raw = json.dumps({"invoice_id": "INV-1", "total_cents": total})
    assert parse_invoice(raw) == {"invoice_id": "INV-1", "total_cents": total}


@pytest.mark.parametrize("bad_id", ["", "  ", None, 123, True])
def test_bad_id(bad_id):
    with pytest.raises(InvoiceError, match="invoice_id"):
        parse_invoice(json.dumps({"invoice_id": bad_id, "total_cents": 1}))


@pytest.mark.parametrize("bad_total", [-1, 12.0, "1299", None, True, False])
def test_bad_total(bad_total):
    with pytest.raises(InvoiceError, match="total_cents"):
        parse_invoice(json.dumps({"invoice_id": "A", "total_cents": bad_total}))


def test_missing_fields_reports_both():
    with pytest.raises(InvoiceError, match="invoice_id.*total_cents"):
        parse_invoice("{}")


@pytest.mark.parametrize("raw", ["", "{", "[]", "null", "{'a': 1}", None])
def test_malformed_or_non_object(raw):
    with pytest.raises(InvoiceError):
        parse_invoice(raw)
```

Run with `pytest`. I haven't executed these tests here.

- **Field names:** I assumed `invoice_id` and `total_cents`; adjust them to your schema.
- **Extra fields:** These are dropped silently.
- **Retries:** Errors are collected, so you can feed the message back to the model in a retry prompt.
- **Prevention:** If your runtime supports JSON schema or grammar-constrained decoding, enable it to reduce failures, but keep this validator as the final check.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
The validator assumes the keys are `invoice_id` and `total_cents`. It never coerces types, so `"100"` and `100.0` are rejected. It also rejects whitespace-only IDs and duplicate keys, and ignores extra fields.

```python
# invoice.py
import json

def _unique_keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate key")
    return data

def validate_invoice(raw: str) -> dict:
    try:
        data = json.loads(raw, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError) as e:
        raise ValueError(f"malformed JSON: {e}") from e

    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")

    invoice_id = data.get("invoice_id")
    if not isinstance(invoice_id, str) or not invoice_id.strip():
        raise ValueError("invoice_id must be a nonempty string")

    total = data.get("total_cents")
    if type(total) is not int or total < 0:  # excludes bool
        raise ValueError("total_cents must be a nonnegative integer")

    return data
```

```python
# test_invoice.py
import pytest
from invoice import validate_invoice

@pytest.mark.parametrize("total", [0, 1250])
def test_valid(total):
    raw = f'{{"invoice_id":"A1","total_cents":{total}}}'
    assert validate_invoice(raw)["total_cents"] == total

@pytest.mark.parametrize("raw", [
    "", "{bad", "[]", "null",
    '```json\n{"invoice_id":"A1","total_cents":1}\n```',
    '{"total_cents":1}',
    '{"invoice_id":"A1"}',
    '{"invoice_id":"","total_cents":1}',
    '{"invoice_id":" ","total_cents":1}',
    '{"invoice_id":7,"total_cents":1}',
    *[f'{{"invoice_id":"A1","total_cents":{v}}}'
      for v in ("true", "false", "-1", "1.0", '"1"', "null", "NaN")],
    '{"invoice_id":"A1","total_cents":1,"total_cents":2}',
])
def test_invalid(raw):
    with pytest.raises(ValueError):
        validate_invoice(raw)
```

Run with `pytest`. On failure, retry the model with the error message, capped at a few attempts. Validation can't detect a well-typed but wrong total, so check amounts against the source invoice.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
Here's a small, dependency-free validator. It parses the raw model output, requires a JSON object, and raises `ValueError` with a clear message on any violation. Field names are assumed to be `invoice_id` and `total_cents`; adjust them if your schema differs.

```python
# invoice_validator.py
import json


class InvoiceValidationError(ValueError):
    pass


def validate_invoice(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        raise InvoiceValidationError(f"malformed JSON: {e}") from None

    if not isinstance(data, dict):
        raise InvoiceValidationError("top-level value must be an object")

    inv_id = data.get("invoice_id")
    if not isinstance(inv_id, str) or not inv_id.strip():
        raise InvoiceValidationError("invoice_id must be a nonempty string")

    total = data.get("total_cents")
    # bool is a subclass of int, so exclude it explicitly
    if type(total) is not int:
        raise InvoiceValidationError("total_cents must be an integer")
    if total < 0:
        raise InvoiceValidationError("total_cents must be nonnegative")

    return {"invoice_id": inv_id, "total_cents": total}
```

```python
# test_invoice_validator.py
import unittest
from invoice_validator import validate_invoice, InvoiceValidationError as E


class TestValidateInvoice(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(
            validate_invoice('{"invoice_id": "INV-1", "total_cents": 0}'),
            {"invoice_id": "INV-1", "total_cents": 0},
        )

    def test_rejects(self):
        bad = [
            "not json",
            "",
            "[1, 2]",
            '{"total_cents": 100}',                        # missing id
            '{"invoice_id": "", "total_cents": 100}',
            '{"invoice_id": "   ", "total_cents": 100}',
            '{"invoice_id": 42, "total_cents": 100}',
            '{"invoice_id": "A"}',                         # missing total
            '{"invoice_id": "A", "total_cents": true}',    # boolean
            '{"invoice_id": "A", "total_cents": "100"}',   # string number
            '{"invoice_id": "A", "total_cents": 1.5}',
            '{"invoice_id": "A", "total_cents": 100.0}',   # float, even if whole
            '{"invoice_id": "A", "total_cents": -1}',
            '{"invoice_id": "A", "total_cents": null}',
        ]
        for raw in bad:
            with self.subTest(raw=raw):
                with self.assertRaises(E):
                    validate_invoice(raw)

    def test_non_string_input(self):
        with self.assertRaises(E):
            validate_invoice(None)


if __name__ == "__main__":
    unittest.main()
```

Notes:
- `type(total) is not int` rejects `True`/`False`, since `bool` subclasses `int`.
- `100.0` is rejected. Coerce it only if you deliberately want leniency.
- Extra fields are ignored. Check `data.keys()` if you need strictness.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
```python
import json

class InvoiceError(ValueError):
    pass

def validate_invoice(raw):
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as e:
        raise InvoiceError(f"malformed JSON: {e}") from None
    if not isinstance(data, dict):
        raise InvoiceError("top-level JSON must be an object")

    inv_id = data.get("invoice_id")
    if not isinstance(inv_id, str) or not inv_id.strip():
        raise InvoiceError("invoice_id must be a nonempty string")

    total = data.get("total_cents")
    if type(total) is not int:  # rejects bool, float, str
        raise InvoiceError("total_cents must be an integer")
    if total < 0:
        raise InvoiceError("total_cents must be nonnegative")

    return {"invoice_id": inv_id, "total_cents": total}
```

Tests (pytest):

```python
import json
import pytest
from validator import validate_invoice, InvoiceError

def ok(**kw):
    return json.dumps({"invoice_id": "INV-1", "total_cents": 100, **kw})

def test_valid():
    assert validate_invoice(ok()) == {"invoice_id": "INV-1", "total_cents": 100}

def test_zero_total():
    assert validate_invoice(ok(total_cents=0))["total_cents"] == 0

@pytest.mark.parametrize("raw", [
    "{bad json", "", None, "[]", "null", '"x"',
    json.dumps({"total_cents": 5}),
    json.dumps({"invoice_id": "A"}),
])
def test_malformed_or_missing(raw):
    with pytest.raises(InvoiceError):
        validate_invoice(raw)

@pytest.mark.parametrize("bad", ["", "   ", 123, None, True, ["a"]])
def test_bad_id(bad):
    with pytest.raises(InvoiceError):
        validate_invoice(ok(invoice_id=bad))

@pytest.mark.parametrize("bad", [True, False, 1.5, 100.0, "100", None, -1])
def test_bad_total(bad):
    with pytest.raises(InvoiceError):
        validate_invoice(ok(total_cents=bad))
```

Notes: `type(total) is not int` is what rejects booleans, since `bool` subclasses `int`. Floats like `100.0` are rejected too; loosen that if your model often emits them. Also, if the model wraps JSON in markdown fences, strip them before validating.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
```python
import json


def validate_invoice(raw: str) -> dict:
    """Return {'invoice_id', 'total_cents'} or raise ValueError."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError, RecursionError) as e:
        raise ValueError(f"malformed JSON: {e}") from e

    if not isinstance(data, dict):
        raise ValueError("top level must be an object")

    invoice_id = data.get("invoice_id")
    if not isinstance(invoice_id, str) or not invoice_id.strip():
        raise ValueError("invoice_id must be a nonempty string")

    total = data.get("total_cents")
    # type() rather than isinstance(): bool is a subclass of int
    if type(total) is not int or total < 0:
        raise ValueError("total_cents must be a nonnegative integer")

    return {"invoice_id": invoice_id.strip(), "total_cents": total}
```

```python
# test_invoice.py (assumes the code above is in invoice.py)
import pytest
from invoice import validate_invoice


@pytest.mark.parametrize("total", [0, 1999])
def test_valid(total):
    raw = f'{{"invoice_id": "INV-1", "total_cents": {total}}}'
    assert validate_invoice(raw) == {"invoice_id": "INV-1", "total_cents": total}


@pytest.mark.parametrize("raw", [
    "",
    "{bad json",
    '```json\n{"invoice_id": "A", "total_cents": 1}\n```',
    "[]",
    "null",
    "{}",
    '{"total_cents": 1}',
    '{"invoice_id": "A"}',
    '{"invoice_id": "  ", "total_cents": 1}',
    '{"invoice_id": 123, "total_cents": 1}',
    '{"invoice_id": "A", "total_cents": true}',
    '{"invoice_id": "A", "total_cents": false}',
    '{"invoice_id": "A", "total_cents": -1}',
    '{"invoice_id": "A", "total_cents": 19.99}',
    '{"invoice_id": "A", "total_cents": 10.0}',
    '{"invoice_id": "A", "total_cents": "1999"}',
    '{"invoice_id": "A", "total_cents": null}',
])
def test_invalid(raw):
    with pytest.raises(ValueError):
        validate_invoice(raw)
```

Run it with `pytest`. I haven't executed these tests.

- **No coercion:** `"1999"` and `10.0` are rejected, since guessing could confuse dollars with cents.
- **Normalization:** whitespace around the ID is stripped, and extra fields are dropped.
- **Markdown fences:** fenced output is rejected. If your model often adds fences, strip them before validating.

To reduce failures at the source, use your runtime's constrained decoding if available, such as llama.cpp grammars or Ollama's JSON schema `format`. On failure, retry with the error message in the prompt, capped at a few attempts. Keep the validator either way: valid structure doesn't guarantee the values match the invoice.
~~~~~~

</details>

## L8

I quantized a pretrained 3B language model to four bits for on-device summarization. Plan a regression test against the original model for factual errors, speed and memory. I have 100 reviewed examples. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Matched decoding/data, factuality checks and realistic profiling.

<details><summary>claude-opus-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Setup**
- Freeze prompts, chat template, tokenizer, context length and runtime version. Use greedy decoding with the same output token cap.
- Run the original (FP16) and 4-bit models on all 100 examples. If the original won't fit on the device, compare quality elsewhere, but measure the 4-bit model on the device.

**Factual errors (primary)**
- Have reviewers, blind to model, mark unsupported claims, wrong numbers, names or dates, negation flips and critical omissions, each as minor or major.
- Compare pairs: count examples where only one model has a major error, then use McNemar's exact test and a bootstrap CI on the difference.
- Double-review a subset to check agreement.

**Speed and memory**
- Use short, median and maximum-length inputs, with warm-up and at least 5 repeats.
- Record load time, time to first token, decode tokens/s, p50/p95 latency and peak memory, including KV cache.
- Add a sustained run to expose thermal throttling.

**Example gates (adjust to your product)**
- Major-error rate rises by ≤2 points, with no new safety-critical errors.
- p95 latency and peak memory fit the device budget.

**Caveat:** 100 examples catch large regressions only. Even zero new failures leaves a 95% upper bound near 3%. If results are borderline, add examples, especially long or number-heavy ones.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Setup**
- Freeze prompts, template, tokenizer, stopping rules and token limit. Use greedy decoding on the target device.
- Exclude any of the 100 examples used for quantization calibration.
- Record model and runtime versions. A runtime change is a second variable.

**Factuality**
- Generate 100 paired outputs. Old reviews don't validate new summaries.
- Blind reviewers to model. Label each summary for unsupported claims, contradictions, wrong names/numbers/negation, and critical omissions.
- Compare pairs and read every newly introduced error. Also check length and empty, truncated or repetitive output.

**Speed and memory**
- On 20 inputs spanning lengths, run each model 5 times in fresh processes, alternating order.
- Measure load time, time to first token, decode tokens/s, total latency (median, p95) and peak process memory, including accelerator memory.
- Repeat under sustained load to catch thermal throttling.

**Release gates (set beforehand; suggested)**
- No new critical errors
- At most 2 net additional failing summaries
- p95 latency at least 20% better
- Peak memory within device budget

One hundred examples cannot detect rare regressions: even zero errors leaves roughly a 3% upper 95% bound.

```python
# fail[i]: True if summary i has any factual error
new = sum(q and not b for b, q in zip(base_fail, quant_fail))
fixed = sum(b and not q for b, q in zip(base_fail, quant_fail))
passed = new - fixed <= 2 and new_critical == 0
```
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Regression plan: FP16 baseline vs. 4-bit**

**Setup**
- Run both models on the **target device** with identical prompts, deterministic (greedy) decoding, the same max tokens and the same tokenizer.
- Fix pass/fail thresholds **before** running, e.g. ≤2-point rise in factual-error rate, ≥1.5× speedup, peak memory under budget.

**Factual errors (100 examples)**
- For each summary, label whether it contains an unsupported or contradicted claim relative to the source. Use blinded reviewers who don't know which model produced it, and present outputs in random order.
- Optionally pre-screen with an NLI model, but have humans make the final call.
- Compare models **paired**. Use McNemar's test on the per-example discordant counts and report a bootstrap CI on the error-rate difference.
- 100 examples only detect large regressions (≈10+ points). Treat the result as a smoke test and expand the set if it's borderline.
- Separately inspect long inputs and numeric or named-entity claims, where quantization often degrades.

**Speed**
- Do warm-up runs first, then measure time-to-first-token, decode tokens/s, and p50/p95 end-to-end latency.
- Repeat each measurement 3×.
- Note thermal state and battery mode.

**Memory**
- Record peak RSS/GPU memory, including KV cache at the maximum input length.

```python
from statsmodels.stats.contingency_tables import mcnemar
import numpy as np
b = sum(e_q and not e_f for e_f, e_q in zip(err_fp, err_q))  # new errors
c = sum(e_f and not e_q for e_f, e_q in zip(err_fp, err_q))  # fixed errors
print(mcnemar([[0, b], [c, 0]], exact=True).pvalue)
d = np.array(err_q, int) - np.array(err_fp, int)
boot = [np.random.choice(d, len(d)).mean() for _ in range(10000)]
print(np.percentile(boot, [2.5, 97.5]))
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Setup**
- Same prompts, tokenizer, decoding (greedy, fixed max tokens), and seed for both models. Run the quantized model on the target device and the original on the same device if it fits; otherwise run it on a server for quality only.

**Factual errors (100 examples)**
- Generate summaries from both models and label each for hallucinations, omissions, and contradictions against the source, using your reviewers' rubric. Blind the labeling by shuffling model identity.
- Metric: the fraction of summaries with at least one factual error, plus errors per summary.
- Compare paired: a McNemar test or paired bootstrap on per-example outcomes. With n=100, only large differences are detectable, so also report confidence intervals and set a tolerance up front (e.g., the upper CI bound on the increase must be ≤5 points).
- Add cheap automatic proxies: ROUGE/BERTScore and an NLI-based consistency score. Use them to flag regressions, not as the pass/fail criterion.
- Inspect every example where the models disagree.

**Speed**
- Measure time to first token, decode tokens/sec, and end-to-end latency at the p50/p95 across your input lengths.
- Do 3 warmup runs, then 5+ repeats per example. Fix thermal and power state, and report device temperature.

**Memory**
- Record peak resident memory, model file size, and KV-cache growth at the longest input.

**Gate**
- Pass if the factual-error increase is within tolerance, speed and memory meet device budgets, and no new failure categories appear (e.g., repetition, truncation).
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Setup:** Run the original and 4-bit models on the same 100 inputs with identical prompts, tokenizer, runtime, output cap and greedy decoding. If the original won't fit on the device, run its quality test elsewhere and say so in the report.

**Factual errors**
- Shuffle and blind the paired summaries.
- Have reviewers label each claim as supported, contradicted or unsupported, and mark severity. Also log key omissions, so that shorter summaries don't look safer.
- Double-review a subset to check agreement.
- Compare summaries with at least one error using McNemar's test and a paired bootstrap CI.

**Speed (target device)**
- Measure load time, time to first token, prefill and decode tokens/s, at p50 and p95.
- Bucket by input length, discard warm-up runs, repeat each run, and include a sustained run for thermal throttling.

**Memory**
- Record file size, peak process memory at the longest context (including KV cache), and out-of-memory failures.

**Suggested gates (set before running)**
- No new critical errors
- Error-rate increase ≤3 points
- p95 latency and peak memory within product budget

**Caveat:** 100 examples catch large regressions only. Even zero new errors leaves an upper 95% bound near 3%. Add long, number-heavy, name-heavy and negation cases, and keep every failure as a permanent test.
~~~~~~

</details>
