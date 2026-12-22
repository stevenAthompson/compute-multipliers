# Classroom language model pretraining

[Follow-up report](../README.md) · [Scores](../judgments.csv)

Open a response to see the text returned by the API. Each primary answer has two independent grades out of four. Repeats were checked for stop reasons only.

## P1

For a class I want to pretrain a 10M-parameter language model from scratch on 2 million tokens. Using the 6ND approximation, compute the training FLOPs for one epoch. How many epochs fit in 6e14 FLOPs? Keep the answer concise, at most 180 words plus any code.

**Review criteria**

1.2e14 FLOPs and 5 epochs.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**One epoch**

FLOPs ≈ 6ND, where N = parameters and D = tokens processed:

6 × (10 × 10⁶) × (2 × 10⁶) = **1.2 × 10¹⁴ FLOPs**

**Epochs in the budget**

6 × 10¹⁴ / 1.2 × 10¹⁴ = **5 epochs** (10M tokens processed in total)

**Notes**

- The factor of 6 is about 2 FLOPs per parameter per token for the forward pass and 4 for the backward pass. It ignores attention's sequence-length-dependent cost, so real usage will be somewhat higher, especially with long contexts.
- N should count parameters used in matrix multiplies. If your 10M includes a large untied embedding table, 6ND overestimates that portion, since lookups are nearly free.
- With 5 parameters per unique token, overfitting is a real risk. Hold out a validation set and stop early if validation loss rises. The Chinchilla heuristic (~20 tokens per parameter) would suggest about 200M tokens for this model, or a model of roughly 100K parameters for 2M tokens.

```python
N, D, budget = 10e6, 2e6, 6e14
per_epoch = 6 * N * D
print(per_epoch, budget / per_epoch)  # 1.2e14, 5.0
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Training FLOPs for one epoch**

FLOPs ≈ 6 × N × D = 6 × (1×10⁷ parameters) × (2×10⁶ tokens) = **1.2×10¹⁴ FLOPs**

**Epochs within budget**

6×10¹⁴ / 1.2×10¹⁴ = **5 epochs**

**Notes for class**

- The 6 comes from about 2ND for the forward pass and 4ND for the backward pass.
- This is an estimate. It ignores optimizer updates and evaluation passes, and can undercount attention costs when the context is long relative to model width.
- In a small model, the embedding parameters can be a large share of N. Embedding lookups cost almost no FLOPs, although a tied output projection does.
- With only 0.2 tokens per parameter, watch validation loss for overfitting, especially across repeated epochs.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
## Training FLOPs per epoch

Using **C ≈ 6ND**:

- N = 10M = 1×10⁷ parameters
- D = 2M = 2×10⁶ tokens

C = 6 × (1×10⁷) × (2×10⁶) = **1.2×10¹⁴ FLOPs per epoch**

## Epochs within budget

6×10¹⁴ ÷ 1.2×10¹⁴ = **5 epochs**

```python
N, D, budget = 10e6, 2e6, 6e14
per_epoch = 6 * N * D          # 1.2e14
epochs = budget / per_epoch    # 5.0
print(per_epoch, epochs)
```

## Practical notes

- **Data-limited:** Chinchilla-optimal training is about 20 tokens per parameter, or roughly 200M tokens for 10M parameters. You have 1% of that, so the model will be heavily undertrained relative to its size.
- **Repetition:** Muennighoff et al. (2023) found that up to about 4 epochs of repeated data is nearly as good as fresh data. Returns diminish after that, so 5 epochs is reasonable.
- **Overfitting:** With this little data, watch validation loss closely. A smaller model (around 1–3M parameters) might generalize as well or better.
- **Approximation limits:** 6ND ignores attention FLOPs, which matter for small models with long contexts. Real hardware utilization is also typically 30–50% of peak, so wall-clock time will exceed the ideal.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Per-epoch FLOPs (6ND):**

C = 6 × N × D = 6 × (10×10⁶) × (2×10⁶) = 1.2×10¹⁴ FLOPs per epoch

**Epochs in 6×10¹⁴ FLOPs:**

6×10¹⁴ / 1.2×10¹⁴ = **5 epochs**

(That is 10M tokens processed in total.)

**Quick check in code:**

```python
N = 10e6      # parameters
D = 2e6       # tokens per epoch
budget = 6e14

flops_per_epoch = 6 * N * D
print(flops_per_epoch)            # 1.2e14
print(budget / flops_per_epoch)   # 5.0
```

**Caveats for your class:**
- 6ND counts forward (~2ND) plus backward (~4ND) matmul FLOPs and ignores attention's sequence-length term, which is small for a model this size only if the context is short. At 10M parameters with a long context, it can matter more.
- Whether N should include embedding parameters is a choice. In a small model the embeddings may be a large share of the 10M, so the "effective" compute could be lower.
- Real hardware utilization is typically 30–50% of peak, so wall-clock time will be longer than the FLOP count suggests.
- Five epochs on 2M tokens is far below the Chinchilla-optimal ~20 tokens per parameter (200M tokens for 10M parameters), so expect the model to be data-limited and to overfit with repeated epochs.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**One epoch**

FLOPs ≈ 6 × N × D, with N = 10⁷ parameters and D = 2 × 10⁶ tokens:

6 × 10⁷ × 2 × 10⁶ = **1.2 × 10¹⁴ FLOPs**

**Epochs in the budget**

6 × 10¹⁴ / 1.2 × 10¹⁴ = **5 epochs** (10M tokens processed in total)

```python
N = 10e6      # parameters
D = 2e6       # tokens per epoch
budget = 6e14

per_epoch = 6 * N * D
print(f"{per_epoch:.1e} FLOPs/epoch, {budget / per_epoch:.1f} epochs")
# 1.2e+14 FLOPs/epoch, 5.0 epochs
```

**Notes**

- The factor of 6 is about 2 FLOPs per parameter per token for the forward pass and 4 for the backward pass. It ignores attention's sequence-length-dependent cost, so the true figure is somewhat higher, especially with long contexts.
- For N, embedding lookup parameters are usually excluded if they are not tied to the output layer. In a 10M model these can be a large share.
- 2M tokens is very small for 10M parameters (Chinchilla's rule of thumb of about 20 tokens per parameter suggests around 200M). Expect overfitting within a few epochs, so track validation loss and consider dropout, a smaller model, or more data.
~~~~~~

</details>

## P2

I pretrain a 5M-parameter language model in a class. My dataset has 51200 tokens. Each update trains on 4 sequences of 128 tokens with no overlap. How many optimizer steps per epoch? Write a helper that drops the final incomplete batch. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

100 steps, floor division.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Each step consumes 4 × 128 = 512 tokens, so one epoch is 51,200 / 512 = **100 optimizer steps**.

```python
def steps_per_epoch(num_tokens, seq_len, batch_size, grad_accum=1, shift_targets=False):
    """Optimizer steps per epoch, dropping any incomplete sequence or batch."""
    if min(seq_len, batch_size, grad_accum) <= 0:
        raise ValueError("seq_len, batch_size and grad_accum must be positive")
    usable = max(num_tokens - int(shift_targets), 0)
    num_sequences = usable // seq_len
    return num_sequences // (batch_size * grad_accum)

print(steps_per_epoch(51_200, 128, 4))                      # 100
print(steps_per_epoch(51_200, 128, 4, shift_targets=True))  # 99
```

**Watch for the off-by-one:** if your targets are the inputs shifted by one token (`y = data[i+1 : i+129]`), the last sequence needs a 51,201st token. You then get only 399 full sequences, which gives 99 steps after dropping the incomplete batch. If you compute the shift inside each 128-token block, as Hugging Face models do with `labels=input_ids`, you keep all 100 steps, with 127 predictions per sequence.

In PyTorch, `DataLoader(dataset, batch_size=4, drop_last=True)` drops the incomplete batch for you, and `len(loader)` should match this helper when `grad_accum=1`.

The model's 5M parameters don't affect the step count.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 2 and 2</summary>

~~~~~~text
**100 steps per epoch** if all 51,200 tokens can be used as inputs: each update uses 4 × 128 = 512 tokens, and 51,200 / 512 = 100.

**Caveat:** next-token prediction needs targets shifted by one. If your 51,200 tokens include those targets, the last input token has no label. You then get only 399 full sequences, or **99 steps** after dropping the incomplete batch.

```python
def get_batches(tokens, batch_size=4, seq_len=128):
    """Yield (inputs, targets), dropping the final incomplete batch."""
    n_seqs = max(len(tokens) - 1, 0) // seq_len
    n_batches = n_seqs // batch_size

    for b in range(n_batches):
        x, y = [], []
        for i in range(b * batch_size, (b + 1) * batch_size):
            start = i * seq_len
            x.append(tokens[start:start + seq_len])
            y.append(tokens[start + 1:start + seq_len + 1])
        yield x, y
```

`len(list(get_batches(tokens)))` gives 99 for 51,200 tokens and 100 for 51,201.

This assumes one optimizer step per batch (no gradient accumulation). The 5M parameter count doesn't affect the step count. If you use PyTorch tensors, wrap `x` and `y` with `torch.stack`.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Steps per epoch: 100**

- Tokens per step = 4 sequences × 128 tokens = 512
- Steps = 51,200 ÷ 512 = **100**, with no leftover tokens, so nothing is dropped here.

**Caveat:** If targets are inputs shifted by one token, the last sequence needs one extra token for its final target. That gives ⌊(51,200 − 1) / 128⌋ = 399 sequences and **99 full steps**. The helper below handles this with `shift_targets=True`.

```python
def steps_per_epoch(num_tokens: int, batch_size: int, seq_len: int,
                    shift_targets: bool = False) -> int:
    """Number of full optimizer steps per epoch.

    Splits tokens into non-overlapping sequences of length `seq_len`,
    groups them into batches of `batch_size`, and drops the final
    incomplete batch (and any leftover tokens).
    """
    if batch_size <= 0 or seq_len <= 0:
        raise ValueError("batch_size and seq_len must be positive")
    usable = num_tokens - 1 if shift_targets else num_tokens
    num_sequences = max(usable, 0) // seq_len
    return num_sequences // batch_size


print(steps_per_epoch(51_200, 4, 128))                      # 100
print(steps_per_epoch(51_200, 4, 128, shift_targets=True))  # 99
```

In PyTorch, `DataLoader(..., batch_size=4, drop_last=True)` gives the same dropping behavior.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Calculation**

- Tokens per batch: 4 × 128 = 512
- Steps per epoch: 51200 / 512 = **100** (it divides evenly, so nothing is dropped here)

**Helper**

```python
def steps_per_epoch(num_tokens: int, batch_size: int = 4, seq_len: int = 128) -> int:
    """Optimizer steps per epoch, dropping the final incomplete batch.

    Sequences are non-overlapping, so leftover tokens that can't fill
    a whole sequence are discarded first, then any incomplete batch.
    """
    num_sequences = num_tokens // seq_len      # full sequences only
    return num_sequences // batch_size         # drop incomplete batch

print(steps_per_epoch(51200))  # 100
```

If you also want the actual batches, a minimal generator:

```python
def batches(tokens, batch_size=4, seq_len=128):
    n_seq = len(tokens) // seq_len
    n_batches = n_seq // batch_size
    for b in range(n_batches):
        start = b * batch_size * seq_len
        chunk = tokens[start : start + batch_size * seq_len]
        yield [chunk[i * seq_len:(i + 1) * seq_len] for i in range(batch_size)]
```

Note: if you're doing next-token prediction with targets shifted by one, each sequence needs 129 tokens (or you lose the last token of the dataset), which could reduce the count slightly. With 51200 tokens exactly, the final sequence would lack a target for its last position, so you'd typically use targets within the 128-token window (predicting 127 positions) or accept 99 full steps with the extra token.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**100 optimizer steps per epoch.**

- Tokens per update: 4 × 128 = 512
- Steps: 51,200 / 512 = 100

```python
def steps_per_epoch(num_tokens, seq_len=128, batch_size=4, shifted_targets=False):
    """Count full batches per epoch, dropping any incomplete final batch."""
    if min(seq_len, batch_size) <= 0:
        raise ValueError("seq_len and batch_size must be positive")
    usable = num_tokens - 1 if shifted_targets else num_tokens
    num_sequences = max(usable, 0) // seq_len
    return num_sequences // batch_size

print(steps_per_epoch(51_200))                        # 100
print(steps_per_epoch(51_200, shifted_targets=True))  # 99
```

**Watch for an off-by-one:** if your dataset builds targets as `y = tokens[i+1 : i+129]`, the last sequence needs one extra token. That leaves 399 full sequences, so dropping the incomplete batch gives 99 steps. If you instead chunk into 128-token blocks and shift inside the model or loss (as Hugging Face causal LM models do), you get 100.

In PyTorch, `DataLoader(dataset, batch_size=4, drop_last=True)` does the same dropping, and `len(loader)` should match this helper. This assumes no gradient accumulation; if you accumulate over `k` batches of 4, divide the steps by `k`. The model's 5M parameter count doesn't affect the step count.
~~~~~~

</details>

## P3

I am pretraining a toy 2M-parameter language model. Show one byte-pair encoding merge on the word counts cat=5, cap=3, dog=2 starting from characters with no end markers. Which pair wins and how often? Write a Python function to count weighted pairs. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

ca wins with 8, adjacent pairs weighted by frequency.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Start:** `c a t` ×5, `c a p` ×3, `d o g` ×2

**Weighted pair counts**

| Pair | Count |
|---|---|
| (c, a) | 5 + 3 = **8** |
| (a, t) | 5 |
| (a, p) | 3 |
| (d, o) | 2 |
| (o, g) | 2 |

**Winner:** `(c, a)`, occurring 8 times. Merge it into the new token `ca`.

**After the merge:** `ca t` ×5, `ca p` ×3, `d o g` ×2

The vocabulary grows from 7 symbols (a, c, d, g, o, p, t) to 8. The next merge would be `(ca, t)`, with count 5.

```python
from collections import Counter

def count_pairs(words):
    """words: dict mapping a tuple of symbols to its corpus frequency."""
    pairs = Counter()
    for symbols, freq in words.items():
        for pair in zip(symbols, symbols[1:]):
            pairs[pair] += freq
    return pairs

words = {tuple("cat"): 5, tuple("cap"): 3, tuple("dog"): 2}
pairs = count_pairs(words)
print(pairs.most_common(1))  # [(('c', 'a'), 8)]
```

For a 2M-parameter model, keep the vocabulary small, since embeddings can dominate the budget: 4,096 tokens × 128 dimensions is already about 524k parameters. Tying the input and output embeddings avoids paying that twice.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Start** (characters, no end markers):

| Word | Count | Symbols |
|---|---|---|
| cat | 5 | `c a t` |
| cap | 3 | `c a p` |
| dog | 2 | `d o g` |

**Weighted pair counts:**

| Pair | Count |
|---|---|
| (c, a) | 5 + 3 = **8** |
| (a, t) | 5 |
| (a, p) | 3 |
| (d, o) | 2 |
| (o, g) | 2 |

**Winner:** `(c, a)`, occurring **8 times**.

**After the merge:**

- `ca t` (5)
- `ca p` (3)
- `d o g` (2)

The new symbol `ca` is added to the vocabulary.

```python
from collections import Counter

def count_pairs(word_counts):
    """word_counts: dict mapping a tuple of symbols to its frequency."""
    pairs = Counter()
    for symbols, freq in word_counts.items():
        for pair in zip(symbols, symbols[1:]):
            pairs[pair] += freq
    return pairs

words = {"cat": 5, "cap": 3, "dog": 2}
corpus = {tuple(w): n for w, n in words.items()}

pairs = count_pairs(corpus)
best = max(pairs, key=pairs.get)
print(best, pairs[best])  # ('c', 'a') 8
```

For further merges, apply the winning merge to the corpus and recount. If there are ties, use a deterministic tie-breaking rule so your tokenizer is reproducible.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
## One BPE merge

**Start (characters):**
- `c a t` ×5
- `c a p` ×3
- `d o g` ×2

**Weighted adjacent-pair counts:**

| Pair | Count |
|------|-------|
| (c, a) | 5 + 3 = **8** |
| (a, t) | 5 |
| (a, p) | 3 |
| (d, o) | 2 |
| (o, g) | 2 |

**Winner:** `(c, a)` with frequency **8**. The new token `ca` is added to the vocabulary.

**After the merge:**
- `ca t` ×5
- `ca p` ×3
- `d o g` ×2

```python
from collections import Counter

def count_pairs(word_counts):
    """word_counts: dict mapping tuple-of-symbols -> frequency."""
    pairs = Counter()
    for symbols, freq in word_counts.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs

def merge(word_counts, pair):
    a, b = pair
    out = {}
    for symbols, freq in word_counts.items():
        new, i = [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                new.append(a + b)
                i += 2
            else:
                new.append(symbols[i])
                i += 1
        out[tuple(new)] = out.get(tuple(new), 0) + freq
    return out

words = {tuple("cat"): 5, tuple("cap"): 3, tuple("dog"): 2}
pairs = count_pairs(words)
best = max(pairs, key=pairs.get)
print(best, pairs[best])   # ('c', 'a') 8
print(merge(words, best))  # {('ca','t'): 5, ('ca','p'): 3, ('d','o','g'): 2}
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Starting tokens:** c a t (5), c a p (3), d o g (2)

**Weighted pair counts:**
- (c,a): 5 + 3 = **8**
- (a,t): 5
- (a,p): 3
- (d,o): 2
- (o,g): 2

**Winner:** (c, a) with count 8.

**After the merge:** `ca t` (5), `ca p` (3), `d o g` (2). The new token `ca` is added to the vocabulary, and the merge rule `c + a → ca` is recorded.

```python
from collections import Counter

def count_pairs(word_counts):
    """word_counts: dict {word: freq}. Words are split into characters."""
    pairs = Counter()
    for word, freq in word_counts.items():
        symbols = list(word)
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs

counts = {"cat": 5, "cap": 3, "dog": 2}
pairs = count_pairs(counts)
print(pairs.most_common(1))   # [(('c', 'a'), 8)]
```

If you run multiple merges, the words must be stored as lists/tuples of tokens (not raw strings) so that previously merged symbols such as `ca` stay intact. In that case, change `list(word)` to use the current tokenization. Ties (e.g., (d,o) and (o,g) at 2) need a deterministic tie-break, such as the lexicographically smallest pair, for reproducible vocabularies.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Start:** `c a t` ×5, `c a p` ×3, `d o g` ×2

**Weighted pair counts**

| Pair | Count |
|---|---|
| (c, a) | 5 + 3 = **8** |
| (a, t) | 5 |
| (a, p) | 3 |
| (d, o) | 2 |
| (o, g) | 2 |

**Winner:** `(c, a)`, occurring 8 times. Add the token `ca` to the vocabulary and record the merge `c a → ca`.

**After the merge:** `ca t` ×5, `ca p` ×3, `d o g` ×2

```python
from collections import Counter

def count_pairs(words):
    """words: dict mapping a tuple of symbols to its corpus count."""
    pairs = Counter()
    for symbols, freq in words.items():
        for pair in zip(symbols, symbols[1:]):
            pairs[pair] += freq
    return pairs

words = {tuple("cat"): 5, tuple("cap"): 3, tuple("dog"): 2}
pairs = count_pairs(words)
print(pairs.most_common(1))  # [(('c', 'a'), 8)]
```

To continue training, apply the merge to every word, recount, and repeat until you reach your target vocabulary size. The next winner would be `(ca, t)` with 5.

For a 2M-parameter model, keep the vocabulary small, since embeddings cost vocab × d_model parameters. For example, 4,096 tokens × 128 dimensions is about 524K parameters, roughly a quarter of your budget, even with tied input and output embeddings.
~~~~~~

</details>

## P4

For a 10M language model trained from scratch on a laptop, the vocabulary has 4096 entries and the hidden size is 256. How many parameters do I save by tying the input embedding and output matrix? Give the PyTorch assignment. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

1048576 parameters, share weight object.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Tying saves **4096 × 256 = 1,048,576 parameters** (about 1.05M), or roughly 10% of a 10M model. In fp32 that is about 4 MB of weights, plus another 8 MB of Adam state and 4 MB of gradients.

```python
self.tok_emb = nn.Embedding(4096, 256)
self.lm_head = nn.Linear(256, 4096, bias=False)
self.lm_head.weight = self.tok_emb.weight
```

The shapes match without a transpose, since `nn.Linear(256, 4096)` stores its weight as `(4096, 256)`.

A few things to watch:

- **Initialization:** `nn.Embedding` defaults to N(0, 1), which makes the initial logits far too large when tied. Use a smaller std:
  ```python
  nn.init.normal_(self.tok_emb.weight, std=0.02)
  ```
- **Bias:** keeping `bias=True` on the head would add 4,096 untied parameters.
- **Counting:** `model.parameters()` deduplicates shared tensors, so the tied matrix is counted once.
- **Compute:** tying saves memory, not FLOPs, as the output projection still runs in full.

You can spend the saved parameters on extra depth or width at the same 10M budget.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Tying saves **4096 × 256 = 1,048,576 parameters**, about 1.05M. That is roughly 10% of a 10M model. Untied, the two matrices would cost about 2.1M.

```python
# inside __init__, with names adjusted to your model
self.tok_emb = nn.Embedding(4096, 256)
self.lm_head = nn.Linear(256, 4096, bias=False)
self.lm_head.weight = self.tok_emb.weight
```

Both weights have shape `(4096, 256)`, so no transpose is needed.

- **Initialization:** `nn.Embedding` defaults to N(0, 1), which gives very large initial logits when reused as the output layer. After any general init pass, use `nn.init.normal_(self.tok_emb.weight, std=0.02)`.
- **Verify:** `model.lm_head.weight is model.tok_emb.weight` should be `True`. `sum(p.numel() for p in model.parameters())` counts the shared tensor once.
- **Saving:** `torch.save(model.state_dict(), ...)` works normally, but `safetensors.torch.save_file` rejects shared tensors. Use `safetensors.torch.save_model` instead.

If you keep the total at 10M, you can spend the saved parameters on additional transformer layers.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Savings:** 4096 × 256 = **1,048,576 parameters** (~1.05M), about 10% of a 10M-parameter model. If the output layer has a bias, those 4,096 bias terms remain untied, so most implementations use `bias=False`.

**PyTorch:**

```python
import torch.nn as nn

class TinyLM(nn.Module):
    def __init__(self, vocab_size=4096, d_model=256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)            # weight: (4096, 256)
        # ... transformer blocks ...
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)   # weight: (4096, 256)
        self.lm_head.weight = self.tok_emb.weight                   # tie: same Parameter object
```

The shapes match directly because `nn.Linear` stores its weight as `(out_features, in_features)` = `(4096, 256)`, the same as the embedding. No transpose is needed.

**Notes:**
- Assign the tie *after* creating both modules. If you run a custom init afterward, it will write to the single shared tensor.
- `sum(p.numel() for p in model.parameters())` counts the shared tensor once, so it will show the reduced count.
- When loading checkpoints, re-tie after `load_state_dict` if you rebuild modules manually.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Savings:** 4096 × 256 = **1,048,576 parameters** (~1.05M).

Without tying, you have two 4096×256 matrices: the input embedding and the output projection (LM head). Tying makes them share one, so you drop one copy. For a ~10M model, that's roughly 10% of the total, which is significant.

**PyTorch assignment:**

```python
self.tok_emb = nn.Embedding(4096, 256)
self.lm_head = nn.Linear(256, 4096, bias=False)

self.lm_head.weight = self.tok_emb.weight  # weight tying
```

Both weights have shape (4096, 256), so they're compatible. The assignment makes them the same `Parameter` object, so gradients from both uses accumulate into it.

**Notes:**
- Use `bias=False` on the head (or keep a separate bias, which is only 4096 extra parameters).
- Do the tying after any custom init, or tie in `__init__` and init once, so the init doesn't get overwritten inconsistently.
- `model.parameters()` de-duplicates shared parameters, so your parameter count will reflect the saving automatically.
- If you use HuggingFace, set `tie_word_embeddings=True` in the config.
- Often, scaling the embedding init to a small std (e.g., 0.02) works well with tying.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Tying saves **4096 × 256 = 1,048,576 parameters**, about 1.05M, or roughly 10% of a 10M model. In fp32 that is 4 MiB of weights, plus another 8 MiB of Adam state during training.

```python
self.tok_emb = nn.Embedding(4096, 256)
self.lm_head = nn.Linear(256, 4096, bias=False)
self.lm_head.weight = self.tok_emb.weight
```

The shapes match directly, since `nn.Linear(256, 4096)` stores its weight as `(4096, 256)`, so no transpose is needed.

A few things to watch:

- **Initialization:** `nn.Embedding` defaults to N(0, 1), which makes the initial logits too large when tied. Use a smaller std:
  ```python
  nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
  ```
- **Bias:** keeping a bias on the output layer would add 4,096 untied parameters.
- **Counting:** `model.parameters()` deduplicates shared tensors, so the tied matrix is counted once.
- **Compute:** tying saves memory, not time; the output projection still costs the same.

At this scale, tying is usually a good default, and you can spend the saved 1M parameters on extra depth or width.
~~~~~~

</details>

## P5

For a high school demo, write a character-level bigram language model from scratch in Python. Train on the string banana with add-one smoothing over its three letters. Show the probability of n after a. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Counts include two a to n transitions, probability 3/5.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
```python
from collections import Counter

text = "banana"
vocab = sorted(set(text))               # ['a', 'b', 'n']

pairs = Counter(zip(text, text[1:]))    # counts of (current, next)
contexts = Counter(text[:-1])           # times each letter has a successor

def prob(nxt, current):
    """P(nxt | current) with add-one smoothing"""
    return (pairs[current, nxt] + 1) / (contexts[current] + len(vocab))

for c in vocab:
    print(f"P({c} | a) = {prob(c, 'a'):.2f}")
```

Output:

```
P(a | a) = 0.20
P(b | a) = 0.20
P(n | a) = 0.60
```

**How it works**

- The bigrams in "banana" are: ba, an, na, an, na.
- The letter `a` is followed by another letter twice, and both times it is `n`. The final `a` has no successor, so it isn't counted as a context.
- Add-one smoothing adds 1 to each of the three possible next letters, so the denominator grows by 3:

**P(n | a) = (2 + 1) / (2 + 3) = 3/5 = 0.6**

**Discussion point:** without smoothing, P(n | a) would be 2/2 = 1, and the model would treat `aa` and `ab` as impossible. Smoothing reserves some probability for pairs it hasn't seen. The three probabilities still sum to 1.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
This bigram model predicts the next character using only the current one. It counts adjacent pairs, then turns the counts into probabilities.

```python
text = "banana"
vocab = sorted(set(text))  # ['a', 'b', 'n']

# Start every count at 0
counts = {a: {b: 0 for b in vocab} for a in vocab}

# Training: count each adjacent pair
for current, nxt in zip(text, text[1:]):
    counts[current][nxt] += 1

def prob(current, nxt):
    """P(nxt | current) with add-one smoothing."""
    total = sum(counts[current].values())
    return (counts[current][nxt] + 1) / (total + len(vocab))

print(f"P(n | a) = {prob('a', 'n'):.2f}")
for ch in vocab:
    print(f"P({ch} | a) = {prob('a', ch):.2f}")
```

Output:

```
P(n | a) = 0.60
P(a | a) = 0.20
P(b | a) = 0.20
P(n | a) = 0.60
```

**By hand:** "banana" contains the pairs `ba, an, na, an, na`. The letter `a` is followed by another character twice, and both times it's `n`. The final `a` has no successor.

P(n | a) = (2 + 1) / (2 + 3) = **0.6**

**Why add one?** Without smoothing, unseen pairs such as `aa` or `ab` would have zero probability. Adding one to each of the three possible next letters says "we haven't seen it, but it isn't impossible."
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
# Character-Level Bigram Model

```python
from collections import defaultdict

text = "banana"
vocab = sorted(set(text))          # ['a', 'b', 'n']

# Count each pair of neighboring letters
counts = defaultdict(lambda: defaultdict(int))
for prev, nxt in zip(text, text[1:]):
    counts[prev][nxt] += 1

def prob(nxt, prev):
    """P(nxt | prev) with add-one (Laplace) smoothing."""
    total = sum(counts[prev].values())
    return (counts[prev][nxt] + 1) / (total + len(vocab))

# Show the full probability table
for prev in vocab:
    row = "  ".join(f"P({n}|{prev})={prob(n, prev):.2f}" for n in vocab)
    print(row)

print(f"\nP(n | a) = {prob('n', 'a'):.2f}")
```

**Output:**
```
P(a|a)=0.20  P(b|a)=0.20  P(n|a)=0.60
P(a|b)=0.50  P(b|b)=0.25  P(n|b)=0.25
P(a|n)=0.67  P(b|n)=0.17  P(n|n)=0.17

P(n | a) = 0.60
```

## How It Works

1. **Bigrams:** "banana" contains the letter pairs `ba, an, na, an, na`.
2. **Counting:** After `a`, we see `n` twice and nothing else. The final `a` has no next letter.
3. **Smoothing:** Add 1 to every possible next letter so unseen pairs aren't impossible:

   P(n | a) = (2 + 1) / (2 + 3) = **3/5 = 0.6**

Without smoothing, P(n | a) would be 1.0. Smoothing reserves some probability for unseen pairs like `aa` and `ab`.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Training string "banana" has bigrams: ba, an, na, an, na. So after "a": n occurs 2 times, and "a" is followed by nothing else (the final a has no successor). Vocabulary is {b, a, n}, size 3.

Add-one smoothing: P(n|a) = (count(a,n) + 1) / (count(a) + V) = (2 + 1) / (2 + 3) = 3/5 = 0.6

Here count(a) is the number of times "a" appears as a context, which is 2 (the final a has no next character).

```python
from collections import defaultdict

text = "banana"
vocab = sorted(set(text))          # ['a', 'b', 'n']
V = len(vocab)

# Count bigrams
counts = defaultdict(lambda: defaultdict(int))
for prev, nxt in zip(text, text[1:]):
    counts[prev][nxt] += 1

def prob(nxt, prev):
    total = sum(counts[prev].values())
    return (counts[prev][nxt] + 1) / (total + V)

print("P(n | a) =", prob("n", "a"))

# Full distribution after 'a'
for c in vocab:
    print(f"P({c} | a) = {prob(c, 'a'):.2f}")
```

**Output:**
```
P(n | a) = 0.6
P(a | a) = 0.20
P(b | a) = 0.20
P(n | a) = 0.60
```

**Explanation:** Without smoothing, P(n|a) would be 2/2 = 1, and everything else would be 0. Add-one smoothing gives every possible next letter a pseudo-count of 1, so unseen pairs like "aa" and "ab" get a small nonzero probability. The probabilities still sum to 1: 0.2 + 0.2 + 0.6.

**Answer: P(n | a) = 3/5 = 0.6**
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
```python
from collections import Counter

text = "banana"
vocab = sorted(set(text))                  # ['a', 'b', 'n']
pairs = Counter(zip(text, text[1:]))       # counts of (current, next)
starts = Counter(text[:-1])                # times each letter has a successor

def prob(nxt, cur):
    return (pairs[cur, nxt] + 1) / (starts[cur] + len(vocab))

for cur in vocab:
    print(cur, {nxt: round(prob(nxt, cur), 3) for nxt in vocab})

print("P(n | a) =", prob("n", "a"))        # 0.6
```

**How it works**

A bigram model predicts the next letter using only the current one. The pairs in "banana" are: ba, an, na, an, na.

- "a" is followed by another letter 2 times (the final "a" has nothing after it, so it isn't counted).
- Both times, the next letter is "n".

Without smoothing, P(n | a) = 2/2 = 1, which would make "aa" and "ab" impossible. Add-one smoothing pretends we saw every pair one extra time:

**P(n | a) = (2 + 1) / (2 + 3) = 3/5 = 0.6**

The other two options, P(a | a) and P(b | a), each get 1/5 = 0.2, so the probabilities sum to 1.

**Class question:** what is P(a | b)? (Answer: (1 + 1) / (1 + 3) = 0.5)
~~~~~~

</details>

## P6

For a classroom exercise, pretrain a tiny decoder-only transformer with fewer than one million parameters on nursery rhymes. Write a PyTorch next-token training step for an existing model that returns logits. Include the input and label shift. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Shift once, flatten logits and labels, clear gradients, backward, step.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
This training step assumes `model(input_ids)` applies a causal mask internally and returns logits shaped `[batch, time, vocab]`.

```python
import torch
import torch.nn.functional as F

def train_step(model, batch, optimizer, pad_id=None, max_norm=1.0):
    """batch: LongTensor [B, T+1] of token IDs, on the model's device."""
    model.train()

    inputs = batch[:, :-1]   # tokens 0..T-1
    labels = batch[:, 1:]    # tokens 1..T

    logits = model(inputs)   # [B, T, V]

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100 if pad_id is None else pad_id,
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()

    return loss.item()
```

Example setup:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
assert sum(p.numel() for p in model.parameters()) < 1_000_000
```

**Notes**

- **Shift once:** the logits at position `t` predict token `t+1`. If your model already shifts labels internally, don't shift here too.
- **Padding:** pass `pad_id` only if it differs from your end-of-text token; otherwise, end-of-text targets are ignored.
- **Sanity check:** initial loss should be near `ln(vocab_size)`, about 4.2 for 65 characters.
- **Overfitting:** nursery rhymes form a tiny dataset, so hold out a few rhymes and track validation loss. Character-level tokens suit this scale.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
This step assumes `model(inputs)` returns logits shaped `[batch, sequence, vocab]`, applies its own causal mask, and that `batch` is a `LongTensor` of token IDs shaped `[batch, sequence + 1]`.

```python
import torch
import torch.nn.functional as F

def train_step(model, batch, optimizer, pad_id=None):
    model.train()
    batch = batch.to(next(model.parameters()).device)

    inputs = batch[:, :-1]   # tokens 0 ... T-1
    labels = batch[:, 1:]    # tokens 1 ... T

    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100 if pad_id is None else pad_id,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()
```

Example setup:

```python
assert sum(p.numel() for p in model.parameters()) < 1_000_000
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss = train_step(model, batch, optimizer, pad_id=0)
```

Use `pad_id=0` only if 0 is reserved for padding. Right-pad short rhymes, or supply an attention mask if your model requires one.

For class, hold out whole rhymes for validation. A tiny model will likely memorize the training data, so comparing training and validation loss makes a useful discussion.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
Below is a minimal training step. The model sees tokens `0..T-1` and learns to predict tokens `1..T`, so inputs and labels are the same sequence offset by one position.

```python
import torch
import torch.nn.functional as F

def train_step(model, batch, optimizer, pad_id=None, clip=1.0):
    """
    batch: LongTensor of token ids, shape (B, T+1)
    model(inputs) -> logits of shape (B, T, vocab_size)
    """
    model.train()

    # Shift: predict token t+1 from tokens <= t
    inputs = batch[:, :-1]   # (B, T)
    labels = batch[:, 1:]    # (B, T)

    logits = model(inputs)   # (B, T, V)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),  # (B*T, V)
        labels.reshape(-1),                   # (B*T,)
        ignore_index=pad_id if pad_id is not None else -100,
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()

    return loss.item()
```

**Usage:**

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
for batch in loader:          # each batch: (B, block_size + 1)
    loss = train_step(model, batch.to(device), optimizer, pad_id=tok.pad_id)
```

**Notes:**
- The model must use a causal mask internally so position *t* can't see future tokens.
- Sample windows of `block_size + 1` tokens so that after the shift you have exactly `block_size` training positions.
- Use `reshape` rather than `view`, because sliced tensors may be non-contiguous.
- For a sub-1M-parameter model, a reasonable configuration is ~4 layers, d_model=128, and a small vocabulary (character-level or ~1k BPE).
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Here is a minimal next-token training step. It assumes `model(input_ids)` returns logits of shape `(batch, seq_len, vocab_size)`.

```python
import torch
import torch.nn.functional as F

def train_step(model, batch, optimizer, max_grad_norm=1.0):
    """
    batch: LongTensor of token ids, shape (B, T+1)
    """
    model.train()

    # Shift: inputs are tokens 0..T-1, labels are tokens 1..T
    input_ids = batch[:, :-1]    # (B, T)
    labels    = batch[:, 1:]     # (B, T)

    logits = model(input_ids)    # (B, T, V)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),  # (B*T, V)
        labels.reshape(-1),                   # (B*T)
        # ignore_index=pad_id,  # uncomment if batches are padded
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    return loss.item()
```

**Notes for the classroom:**

- **The shift:** at position *t*, the model sees tokens up to *t* and is trained to predict token *t+1*. That's why inputs drop the last token and labels drop the first.
- **Causal mask:** the model itself must apply it, otherwise it can simply read the answer from the input.
- **Sanity check:** the initial loss should be about `ln(vocab_size)`. For a 100-token vocabulary, that's about 4.6.
- **Perplexity:** compute it as `exp(loss)`.
- **Setup:** use a character-level or small BPE vocabulary to stay under one million parameters.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
This step assumes `model(x)` returns logits of shape `(batch, seq, vocab)` and that the model applies its own causal mask.

```python
import torch
import torch.nn.functional as F

def train_step(model, optimizer, tokens, pad_id=None, max_norm=1.0):
    """tokens: LongTensor of shape (batch, seq_len + 1)"""
    model.train()
    tokens = tokens.to(next(model.parameters()).device)

    x = tokens[:, :-1]   # input:  t0 ... t(n-1)
    y = tokens[:, 1:]    # labels: t1 ... tn

    logits = model(x)    # (B, T, V)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        ignore_index=-100 if pad_id is None else pad_id,
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    return loss.item()
```

Notes:

- **Shift once.** If your model already shifts labels internally, don't do it here too.
- **Check the mask.** Without causal masking, the model sees the answers and loss falls suspiciously close to zero.
- **Sanity check.** Initial loss should be near `ln(vocab_size)`, about 4.2 for 65 characters.
- **Padding.** Pass `pad_id` only if it's a dedicated token, not one that also marks the end of a rhyme.
- **Starting point.** Try AdamW with a learning rate of `3e-4` and character-level tokens. Nursery rhymes are a tiny dataset, so expect memorization and hold out a few rhymes to demonstrate overfitting.
~~~~~~

</details>

## P7

I am pretraining a 20M-parameter language model from scratch for a university lab. Give an AdamW learning-rate schedule with linear warmup and cosine decay over 1000 updates. Write a small Python function and state its endpoint values. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Coherent schedule, indexing and endpoints.

<details><summary>claude-opus-5-6 · frontier_llm</summary>

~~~~~~text
(No visible answer)
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
This uses a peak of 1e-3, 100 warmup updates (10%) and a floor of 1e-4. These are reasonable starting values for a 20M model, not tuned optima.

```python
import math

def lr_at(step, total=1000, warmup=100, peak=1e-3, floor=1e-4):
    """Learning rate for 0-indexed update `step`."""
    if not 0 <= step < total:
        raise ValueError("step out of range")
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup + 1) / (total - warmup)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))

# Set before each optimizer.step()
# for group in optimizer.param_groups:
#     group["lr"] = lr_at(step)
```

**Endpoint values**

| Step | Phase | LR |
|---|---|---|
| 0 | first update | 1e-5 |
| 99 | warmup end (peak) | 1e-3 |
| 999 | final update | 1e-4 |

Suggested AdamW settings: `betas=(0.9, 0.95)`, `weight_decay=0.1`, with no decay on biases or normalization weights. Clip the gradient norm at 1.0.

Here, "update" means an optimizer step, so with gradient accumulation, don't advance `step` per microbatch. If the loss spikes, try a peak of 6e-4.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
## Schedule

- **Optimizer:** AdamW with betas=(0.9, 0.95), weight_decay=0.1 and eps=1e-8.
- **Peak LR:** 1e-3, a common choice for models around 20M parameters.
- **Warmup:** linear over the first 100 updates (10%).
- **Decay:** cosine down to a minimum of 1e-4 (10% of peak) by the final update.

```python
import math

def lr_at(step, total=1000, warmup=100, peak=1e-3, min_lr=1e-4):
    """LR for update index step in [0, total-1]."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / (total - 1 - warmup)  # 0 -> 1
    return min_lr + 0.5 * (peak - min_lr) * (1 + math.cos(math.pi * progress))
```

To use it in PyTorch, set the optimizer's `lr` to 1.0 and pass `lambda s: lr_at(s)` to `LambdaLR`. Alternatively, set `param_group["lr"] = lr_at(step)` before each update.

## Endpoint values

| Step | LR |
|---|---|
| 0 (first update) | 1.0e-5 |
| 99–100 (peak) | 1.0e-3 |
| 549 (midpoint of decay) | 5.5e-4 |
| 999 (last update) | 1.0e-4 |

## Tuning

If loss spikes, lower the peak to 6e-4. If training seems slow, try 2e-3.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Here is a schedule with linear warmup for 100 steps (10%), then cosine decay to 10% of the peak LR.

```python
import math

def lr_at(step, total=1000, warmup=100, peak=1e-3, min_lr=1e-4):
    """step is 0-indexed: 0..total-1"""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / (total - warmup - 1)  # 0 -> 1
    return min_lr + 0.5 * (peak - min_lr) * (1 + math.cos(math.pi * progress))
```

Use it each update:

```python
for step in range(1000):
    for g in optimizer.param_groups:
        g["lr"] = lr_at(step)
    ...
    optimizer.step()
```

**Endpoint values**
- Step 0: 1e-5 (peak/100)
- Step 99 (end of warmup): 1e-3 (peak)
- Step 100: 1e-3 (cos(0) = 1)
- Step 999 (final): 1e-4 (min_lr)

**Suggested AdamW settings** for a ~20M model:
- Peak LR 1e-3 (range 6e-4 to 3e-3 is reasonable; lower it if the loss spikes)
- betas = (0.9, 0.95), eps = 1e-8
- weight_decay = 0.1, applied to weight matrices but not to biases or LayerNorm parameters
- Gradient clipping at 1.0

Note that 1000 updates is very short for pretraining, so the batch size and tokens per update matter a lot. If the loss is still dropping quickly at the end, extend the run rather than lowering the LR further.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · frontier_llm</summary>

~~~~~~text
(No visible answer)
~~~~~~

</details>

## P8

I have one laptop and two small text corpora for pretraining a 15M-parameter language model. Design a data mixing experiment to compare a 50/50 sample with a 90/10 sample. Explain how to measure generalization and avoid leakage. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Matched token budget, held-out metrics per domain and contamination controls.

<details><summary>claude-opus-5-6 · frontier_llm</summary>

~~~~~~text
(No visible answer)
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Design.** Call the corpora A and B. Compare 50/50, 90A/10B, and also 10A/90B if affordable, so the ratio isn't confounded with which corpus dominates.

Hold the model, initialization seeds, tokenizer, optimizer, and training-token count *N* fixed. Ratios are by tokens. Choose *N* ≤ the smaller training corpus / 0.9 to avoid repetition. Run three paired seeds.

**Leakage control.** Before splitting, remove exact and near duplicates across *both* corpora. Split 80/10/10 by source (author, site, or repository), not by chunk. Train the tokenizer only on training data, using an equal mix, and share it across runs.

**Generalization.** Tune and checkpoint on validation data. Evaluate the test set once. Report token-weighted cross-entropy on A and B separately, their equal average, and your expected deployment mix. Add an untouched third source to test out-of-domain transfer. Report paired seed differences with document-bootstrap intervals. Predefine the primary metric.

```python
import random

def sample(docs, budget, seed):
    docs = docs[:]
    random.Random(seed).shuffle(docs)
    out = []
    for d in docs:  # d: token list
        take = d[:budget]
        if take: out.append(take)
        budget -= len(take)
        if not budget: return out
    raise ValueError("Corpus too small")

def mix(a, b, frac_a, N, seed):
    n = round(N * frac_a)
    docs = sample(a, n, seed) + sample(b, N-n, seed+1)
    random.Random(seed+2).shuffle(docs)
    return docs
```
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
## Design

**Setup:** Corpora A and B. Train two identical 15M models: Mix-50 (50% A / 50% B) and Mix-90 (90% A / 10% B). Use the **same token budget** (e.g., 100M tokens), tokenizer, hyperparameters, and seeds. Run **3 seeds per mix** to estimate variance.

**Avoid leakage:**
1. Deduplicate *before* splitting, using exact and near-duplicate matching (MinHash or n-gram overlap).
2. Split at the **document level**, not the token level, into train/val/test for each corpus.
3. Train the tokenizer on training splits only.
4. Check 13-gram overlap between train and test, and drop any contaminated test documents.
5. Use validation only for checkpoint selection. Touch test once.

**Measure generalization:**
- Report held-out loss or perplexity **separately** on A-test and B-test, plus their macro-average.
- Add a third, out-of-distribution held-out set (C) to test transfer beyond either corpus.
- Plot loss vs. tokens to compare learning curves.
- Report mean ± std across seeds. Treat differences smaller than the seed noise as inconclusive.

**Watch out:** Upsampling a small corpus means repeated epochs, which can cause memorization. Log epochs per corpus.

```python
import random
def batches(A, B, pA, n, seed):
    r = random.Random(seed)
    for _ in range(n):
        src = A if r.random() < pA else B
        yield r.choice(src)   # A, B = train-split chunks only

for pA in (0.5, 0.9):
    for seed in (0, 1, 2):
        model = train(batches(A_tr, B_tr, pA, N, seed), seed=seed)
        log(pA, seed, ppl(model, A_te), ppl(model, B_te), ppl(model, C_te))
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 2 and 2</summary>

~~~~~~text
**Setup**
- Corpora A and B. Split each into train/val/test *by document* (90/5/5) before any mixing. Dedupe within and across corpora (e.g., hash 13-gram shingles or MinHash) so no near-duplicates span splits.
- Fix a token budget (e.g., 200M tokens) and the same tokenizer (trained on the train splits only, with the same mix for both arms, or on a neutral 50/50 mix).
- Arms: 50/50 vs 90/10 (A/B). Sample by tokens, not documents. If B is small, 10% may mean multiple epochs, so report epochs per corpus.
- Identical model, hyperparameters, LR schedule, and data order seed. Run 3 seeds per arm, since a laptop-scale model is noisy.

**Measurement**
- Evaluate bits-per-byte (not per-token) on held-out A-test and B-test separately, plus an equal-weight average. Bits-per-byte makes the comparison tokenizer-independent.
- Add an out-of-distribution test set (a third corpus) to assess generalization.
- Track the train–val gap and the curves, since repeated B data may overfit.
- Compare with mean ± std across seeds; pick the winner on validation, and touch test only once at the end.

**Leakage checks**
- Split before dedupe/mixing; no tuning on test.
- Verify zero shingle overlap between train and eval.

```python
import random
def mix(a_docs, b_docs, pA, budget, seed):
    r = random.Random(seed); out = []; n = {"a":0,"b":0}
    while sum(n.values()) < budget:
        k = "a" if r.random() < pA else "b"
        src = a_docs if k == "a" else b_docs
        d = r.choice(src); out.append(d); n[k] += len(d)
    return out
```
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · frontier_llm</summary>

~~~~~~text
(No visible answer)
~~~~~~

</details>
