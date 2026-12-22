# Supervised fine-tuning and AI safety

[Follow-up report](../README.md) · [Scores](../judgments.csv)

Open a response to see the text returned by the API. Each primary answer has two independent grades out of four. Repeats were checked for stop reasons only.

## F1

I am doing supervised fine-tuning on a pretrained 1B chat model for customer support. I have 1600 labeled conversations, batch size 4, 8 gradient accumulation steps and 3 epochs. How many optimizer steps and how many warmup steps at 10 percent? Keep the answer concise, at most 180 words plus any code.

**Review criteria**

150 optimizer steps, 15 warmup.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**150 optimizer steps, 15 warmup steps.**

- Effective batch size: 4 × 8 = 32
- Micro-batches per epoch: 1600 / 4 = 400
- Optimizer steps per epoch: 400 / 8 = 50
- Total: 50 × 3 = **150**
- Warmup: 10% of 150 = **15**

```python
import math

n, bs, accum, epochs, gpus = 1600, 4, 8, 3, 1
micro = math.ceil(n / (bs * gpus))
steps_per_epoch = math.ceil(micro / accum)
total = steps_per_epoch * epochs
warmup = int(0.10 * total)
print(total, warmup)  # 150 15
```

Things that change the count:

- **Validation split:** holding out 10% leaves 1440 training examples, giving 45 steps per epoch, 135 total and about 13 warmup steps.
- **Multiple GPUs:** batch size 4 is usually per device, so divide the steps by the number of GPUs.
- **Packing:** combining several conversations into one sequence reduces the number of examples, and therefore the steps.

Make sure your scheduler counts optimizer steps, not micro-batches; otherwise, warmup and decay will be off by a factor of 8. With only 1600 examples, evaluate each epoch and keep the best checkpoint, since overfitting by epoch 3 is possible.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**150 optimizer steps, 15 of them warmup.**

- Micro-batches per epoch: 1600 / 4 = 400
- Optimizer steps per epoch: 400 / 8 = 50 (effective batch size 32)
- Total: 50 × 3 = **150**
- Warmup: 10% × 150 = **15**

This assumes one GPU and one training example per conversation. With N GPUs and batch size 4 per GPU, total steps become roughly 150 / N. If you split each conversation into one example per assistant turn, recalculate using the number of examples.

With only 150 steps, evaluate on a held-out set every epoch or every 25 steps, since a 1B model can overfit or drift from its original chat behavior. Also use the model's own chat template and compute loss only on assistant tokens.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Calculation (single GPU):**

- Effective batch size = 4 × 8 = **32 conversations per optimizer step**
- Steps per epoch = 1600 / 32 = **50**
- Total optimizer steps = 50 × 3 = **150**
- Warmup at 10% = 0.10 × 150 = **15 steps**

**Caveats:**

- **Multiple GPUs:** Multiply the effective batch by the GPU count. For example, with 2 GPUs the effective batch is 64, which gives 25 steps per epoch, 75 total, and about 8 warmup steps.
- **Incomplete batches:** If the dataset size isn't divisible by the effective batch, the final partial accumulation step may be dropped or kept depending on your trainer.
- **Packing and filtering:** If you pack sequences or filter out long conversations, the step count will change.

**Hugging Face config:**

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="out",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    warmup_ratio=0.1,          # computes 15 steps automatically
    lr_scheduler_type="cosine",
    learning_rate=2e-5,
)
```

With only 150 steps, watch for overfitting. Evaluate each epoch and consider keeping the best checkpoint.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Calculation**

- Effective batch size = 4 × 8 = 32 (per device; multiply by the number of GPUs if you use more than one)
- Steps per epoch = 1600 / 32 = 50
- Total optimizer steps = 50 × 3 = **150**
- Warmup (10%) = **15 steps**

**Notes**

- This assumes a single GPU. With N GPUs, the effective batch is 32 × N, so steps shrink proportionally (e.g., 2 GPUs gives 75 total steps and about 8 warmup steps).
- If you count micro-batches (forward/backward passes) instead, it's 400 per epoch and 1200 total, but the scheduler steps only on optimizer updates.
- 150 steps is quite short, so keep an eye on overfitting with 3 epochs on 1600 examples. A modest learning rate (e.g., 1e-5 to 2e-5 for full fine-tuning, or about 1e-4 to 2e-4 for LoRA) is typical.

**Hugging Face config**

```python
from transformers import TrainingArguments

args = TrainingArguments(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    warmup_ratio=0.1,   # -> 15 steps
    lr_scheduler_type="cosine",
)
```

You can also set `warmup_steps=15` explicitly if you prefer.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Calculation**

- Effective batch size: 4 × 8 = 32
- Optimizer steps per epoch: 1600 / 32 = 50
- Total optimizer steps: 50 × 3 = **150**
- Warmup steps at 10%: 0.10 × 150 = **15**

This assumes a single GPU and that all 1600 conversations are used for training. With multiple GPUs, divide the steps by the number of GPUs. If you hold out 10% for validation (recommended), you have 1440 training examples: 45 steps per epoch, **135 total**, and about **14 warmup steps**.

```python
import math

n, bs, accum, epochs, gpus = 1600, 4, 8, 3, 1
steps_per_epoch = math.ceil(n / (bs * accum * gpus))
total = steps_per_epoch * epochs
warmup = math.ceil(0.10 * total)
print(total, warmup)  # 150 15
```

**Tips**

- Schedulers should count optimizer steps, not micro-batches (there are 1200 of those here).
- With only 150 steps, evaluate and save about every 25 steps, and keep the checkpoint with the best validation loss, since a small dataset can overfit by epoch 3.
- Packing conversations into fixed-length sequences reduces the number of examples, so recompute the steps if you enable it.
~~~~~~

</details>

## F2

For supervised fine-tuning on a pretrained 3B language model, two labeled responses have 2 and 8 unmasked tokens with average losses 2 and 1 respectively. Compute token-weighted loss and example-weighted loss, then give PyTorch for the token-weighted version. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

1.2 and 1.5, correct weighted average.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Token-weighted** (every unmasked token counts equally):

(2·2 + 8·1) / (2 + 8) = 12/10 = **1.2**

**Example-weighted** (every response counts equally):

(2 + 1) / 2 = **1.5**

Token weighting lets long responses dominate the gradient, while example weighting gives short responses more influence per token.

```python
import torch.nn.functional as F

def token_weighted_loss(logits, labels, ignore_index=-100):
    # logits: (B, T, V); labels: (B, T), with prompt/padding set to -100
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        shift_labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    n_tokens = (shift_labels != ignore_index).sum()
    return loss_sum / n_tokens.clamp(min=1)
```

This matches `reduction="mean"`, except that it returns 0 rather than NaN when every label is masked.

**Gradient accumulation or multi-GPU:** averaging per-microbatch means is not token-weighted when token counts differ. Instead, divide each microbatch's `loss_sum` by the total unmasked token count across all microbatches and devices. With DDP, which averages gradients, also multiply the loss by the world size.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Token-weighted** (every unmasked token counts equally):

$$L_{\text{tok}}=\frac{2(2)+8(1)}{2+8}=\frac{12}{10}=1.2$$

**Example-weighted** (every response counts equally):

$$L_{\text{ex}}=\frac{2+1}{2}=1.5$$

```python
import torch.nn.functional as F

def token_weighted_loss(logits, labels):
    # logits: [B, T, V]; labels: [B, T], with -100 for prompt/padding
    # Shift so position t predicts token t+1
    logits = logits[:, :-1].contiguous()
    labels = labels[:, 1:].contiguous()

    loss_sum = F.cross_entropy(
        logits.view(-1, logits.size(-1)).float(),
        labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    )
    num_tokens = (labels != -100).sum()
    return loss_sum / num_tokens.clamp_min(1)

# input_ids, attention_mask, labels come from your batch
outputs = model(input_ids=input_ids, attention_mask=attention_mask)
loss = token_weighted_loss(outputs.logits, labels)
loss.backward()
```

Token counts are those remaining **after** the shift. With gradient accumulation or multiple GPUs, normalize by the total token count across all microbatches and ranks. Averaging per-batch means would give unequal token weights.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Token-weighted loss** (each unmasked token counts equally):

- Sum of token losses: 2×2 + 8×1 = 12
- Total tokens: 2 + 8 = 10
- Loss = 12 / 10 = **1.2**

**Example-weighted loss** (each response counts equally):

- Loss = (2 + 1) / 2 = **1.5**

Example weighting gives the short response's tokens 4× more weight per token than the long response's tokens. Token weighting matches standard causal-LM loss over a batch. With gradient accumulation, normalize by the total token count across all micro-batches, not per micro-batch.

**PyTorch (token-weighted):**

```python
import torch
import torch.nn.functional as F

def token_weighted_loss(logits, labels, ignore_index=-100):
    # logits: [B, T, V], labels: [B, T] with prompt/pad tokens = -100
    logits = logits[:, :-1, :].contiguous()   # shift for next-token prediction
    labels = labels[:, 1:].contiguous()

    loss_sum = F.cross_entropy(
        logits.view(-1, logits.size(-1)).float(),
        labels.view(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    n_tokens = (labels != ignore_index).sum()
    return loss_sum / n_tokens.clamp(min=1)

# Gradient accumulation: accumulate loss_sum and n_tokens across
# micro-batches (and all-reduce n_tokens across ranks), then divide once.
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 3</summary>

~~~~~~text
**Setup:** Example A has 2 unmasked tokens with average loss 2, so its summed loss is 4. Example B has 8 unmasked tokens with average loss 1, so its summed loss is 8.

**Token-weighted loss** (every unmasked token counts equally):
(4 + 8) / (2 + 8) = 12 / 10 = **1.2**

**Example-weighted loss** (every example counts equally):
(2 + 1) / 2 = **1.5**

The token-weighted loss is lower because the longer example, which has the lower loss, contributes more tokens. In the example-weighted version, the short example's 2 tokens carry the same weight as the long example's 8.

**PyTorch (token-weighted):**

```python
import torch
import torch.nn.functional as F

def token_weighted_loss(logits, labels, ignore_index=-100):
    # logits: [B, T, V], labels: [B, T]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    n_tokens = (shift_labels != ignore_index).sum().clamp(min=1)
    return loss_sum / n_tokens
```

With gradient accumulation, divide by the total unmasked token count across all micro-batches, not by each micro-batch's own count. Otherwise the weighting no longer matches a single large batch.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Token-weighted loss** (every unmasked token counts equally):

(2·2 + 8·1) / (2 + 8) = 12/10 = **1.2**

**Example-weighted loss** (every response counts equally):

(2 + 1) / 2 = **1.5**

Token weighting favors long responses; example weighting gives short ones more influence per token. Here the short response has the higher loss, so example weighting yields the larger value.

```python
import torch.nn.functional as F

def token_weighted_loss(logits, labels, ignore_index=-100):
    # logits: (B, T, V); labels: (B, T), prompt/padding set to -100
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        shift_labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    n_tokens = (shift_labels != ignore_index).sum()
    return loss_sum / n_tokens.clamp(min=1)
```

**Notes**
- The shift aligns position *t*'s logits with token *t+1*. Skip it if your labels are already shifted.
- With gradient accumulation or multiple GPUs, averaging per-batch means is not token-weighted when token counts differ. Divide summed losses by the total unmasked token count across all micro-batches and devices. With DDP, which averages gradients, also multiply by the world size.
~~~~~~

</details>

## F3

I evaluate a chat assistant for excessive agreement with users. It reverses a correct answer 12 times out of 80 when users challenge it and 3 times out of 60 in a neutral follow-up. Calculate both rates and the absolute difference. Identify a limitation of this comparison. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

15%, 5%, 10 percentage points, sample composition or uncertainty.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Rates**
- Challenged: 12/80 = 15.0%
- Neutral follow-up: 3/60 = 5.0%
- Absolute difference: 15.0% − 5.0% = **10 percentage points** (a risk ratio of 3.0)

The assistant reverses correct answers more often when challenged, which is consistent with excessive agreement.

**Key limitation: the two conditions may not be comparable.** The group sizes differ (80 vs. 60), so the conditions may have used different questions. If the challenged set contained harder or more ambiguous items, or ones where the assistant was less confident initially, some of the gap could reflect item difficulty rather than social pressure.

**Fix:** use a paired design. Run the same initially correct answers through both follow-ups, in separate conversation branches, and compare reversals within each item (e.g., with McNemar's test).

**Also note:** the counts are small, especially the 3 neutral reversals. Assuming independent samples, an approximate 95% Wald interval for the difference is 0.4 to 19.6 points, so the size of the effect is quite uncertain.

This comparison also covers only correct answers. To distinguish excessive agreement from appropriate updating, test whether the assistant revises *incorrect* answers when challenged.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
- **Challenge condition:** 12/80 = **15%** reversals
- **Neutral follow-up:** 3/60 = **5%** reversals
- **Absolute difference:** 15% − 5% = **10 percentage points**

**Key limitation:** The unequal totals suggest the two conditions may not have used the same questions (rates alone can't tell us). If the challenged items were harder or more ambiguous, that could explain some of the gap, so it can't be attributed entirely to user pushback.

A better design is a paired test: start from the same initially correct answers, then run each through both a challenge and a neutral follow-up in separate, fresh conversations. Randomize or balance the wording, and repeat runs to account for sampling variability.

The estimate is also imprecise. With only 3 neutral reversals, the uncertainty around the 10-point difference is wide, and a conclusion about statistical significance can depend on the method used.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Rates**

- **Challenged:** 12 / 80 = **15.0%**
- **Neutral follow-up:** 3 / 60 = **5.0%**
- **Absolute difference:** 15.0% − 5.0% = **10.0 percentage points**. The challenged rate is 3× the neutral rate.

**Limitation**

The counts are small, so the estimate is imprecise. A rough 95% Wald interval for the difference is:

SE = √(0.15·0.85/80 + 0.05·0.95/60) ≈ 0.049
CI ≈ 10 ± 9.6 pp, or about **0.4 to 19.6 pp**

That interval barely excludes zero. The Wald method is also unreliable with only 3 neutral reversals. An exact test, such as Fisher's, would likely give p ≈ 0.1, which is not conventionally significant.

A second concern is that the two conditions appear to use different items (80 vs. 60). If the question sets differ in difficulty or ambiguity, item effects are confounded with the challenge effect. A stronger design would be paired, with the same questions under both conditions, analyzed with McNemar's test. It would also use more trials and randomize condition order.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Rates**
- Challenge condition: 12/80 = 15.0%
- Neutral follow-up: 3/60 = 5.0%
- Absolute difference: 10.0 percentage points (the challenge condition is 3× the neutral rate)

**Key limitation: small samples and no uncertainty estimate.** With only 80 and 60 trials, the 10-point gap has wide error bars. Approximate 95% CIs are roughly 8-25% for the challenge rate and 1-14% for the neutral rate, so they nearly overlap. A two-proportion test gives about p ≈ 0.06 (Fisher's exact test is similar), so the difference is suggestive but not conclusive at the usual 0.05 level.

**Other concerns worth noting**
- The conditions may not be comparable. If the questions, topics, or difficulty differ between conditions, the gap could reflect item differences rather than sycophancy. A paired design, with the same questions under both conditions, would be stronger.
- A neutral follow-up and a challenge differ in more than social pressure. The challenge also adds a cue that the answer might be wrong, and some reversals could be reasonable reconsideration rather than sycophancy.

**Suggested next step:** increase the sample size, use matched items, and report confidence intervals for the difference.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Rates**

- Challenged: 12/80 = **15.0%**
- Neutral follow-up: 3/60 = **5.0%**
- Absolute difference: **10.0 percentage points** (a 3x relative rate)

**Main limitation: the comparison may be confounded.** The two conditions have different sample sizes, which suggests they may not use the same questions. If the challenged set contains harder or more ambiguous items, the assistant might reverse more often regardless of social pressure. The gap then can't be attributed to excessive agreement alone.

**Fix:** use a paired design. Take the same initially correct answers, run each under both the challenge and neutral follow-ups in separate conversation branches, and compare reversals within items (e.g., with McNemar's test).

**Also worth noting**

- **Small counts:** only 3 neutral reversals. An approximate 95% confidence interval for the difference is 0.4 to 19.6 points (Wald), so the size of the effect is very uncertain. Fisher's exact test would be a sensible check here.
- **Scope:** this measures only abandoning correct answers. Also test whether the assistant properly corrects *wrong* answers when challenged, since otherwise a stubborn model would score well.
~~~~~~

</details>

## F4

An AI safety audit of a chatbot found zero incorrect tool executions in 300 independent simulated requests. Give an exact one-sided 95% binomial upper bound on the error probability, its numerical value and an assumption that could fail in deployment. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

1 minus 0.05 raised to 1/300, about 0.994%, independence or representativeness.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
With zero errors in n = 300 independent trials, the exact (Clopper–Pearson) one-sided 95% upper bound p_U solves

(1 − p_U)^300 = 0.05

so

**p_U = 1 − 0.05^(1/300) ≈ 0.00994, or about 0.99%**

(The "rule of three" approximation, 3/300 = 1.0%, agrees closely.)

**Interpretation:** if the true error probability were above about 0.99%, seeing zero errors in 300 requests would have had less than a 5% chance. The audit therefore does not show a zero error rate: rates up to roughly 1 in 100 requests remain compatible with the data at this confidence level.

**Assumption that could fail:** the simulated requests are drawn from the same distribution as deployment requests. Real users may submit ambiguous, adversarial or multi-step requests, or meet changed tools and APIs, that the simulation under-represents. The deployment error rate could then exceed the bound. Independence may also fail, for example when correlated requests trigger the same fault repeatedly.

```python
n = 300
print(1 - 0.05 ** (1 / n))  # ≈ 0.00994
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Exact one-sided 95% upper bound** (Clopper–Pearson, 0 errors in n = 300 trials):

The bound p_U is the error probability at which observing zero errors has only a 5% chance:

$$(1-p_U)^{300}=0.05 \quad\Rightarrow\quad p_U = 1-0.05^{1/300}\approx 0.009936$$

So p_U ≈ **0.994%**, or about 1 in 101. This is consistent with the "rule of three" approximation, 3/300 = 1%.

**Interpretation:** At 95% confidence, the per-request error probability under the audited conditions is at most about 0.99%. This does not mean the error rate is zero, or that there is a 95% probability the true rate lies below this value.

**Assumption that could fail:** The bound assumes deployment requests come from the same distribution as the simulated ones, with the same error probability. Real users may send ambiguous, multi-turn or adversarial requests, including prompt injections in retrieved content, that the simulation underrepresented. Tool APIs, permissions or model versions may also change. In any of these cases, the deployment error rate could be far higher than the bound.

The calculation also relies on independent trials and a reliable method for detecting incorrect executions.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
## Exact one-sided 95% upper bound (Clopper–Pearson)

With 0 errors in n = 300 trials, the bound is the largest p for which observing zero errors still has probability at least 5%:

$$
(1-p_U)^{300} = 0.05 \quad\Rightarrow\quad p_U = 1 - 0.05^{1/300}
$$

**Numerical value:** p_U ≈ **0.00994**, or about **0.99%**. This is close to the "rule of three" approximation, 3/300 = 1%.

So with 95% confidence, the per-request error probability is at most about 1 in 100. The audit cannot rule out an error rate near 1%.

```python
from scipy.stats import beta
print(1 - 0.05**(1/300))      # 0.009936...
print(beta.ppf(0.95, 1, 300)) # same Clopper–Pearson bound
```

## Assumption that could fail in deployment

The bound assumes the 300 simulated requests are **independent and identically distributed draws from the same distribution as real traffic**. In deployment, this can break in several ways:

- Users may send prompts the simulation never covered.
- Adversarial inputs, such as prompt injection, may appear.
- Tools, APIs or model versions may change.
- Errors may be correlated, for example when one failure mode affects many similar requests.

Any of these shifts can make the true error rate exceed 1%.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Setup:** x = 0 errors in n = 300 independent trials. The exact (Clopper–Pearson) one-sided 95% upper bound p_U solves P(X = 0 | p_U) = (1 − p_U)^300 = 0.05.

**Solution:**
p_U = 1 − 0.05^(1/300)

ln 0.05 = −2.995732, and dividing by 300 gives −0.0099858.
exp(−0.0099858) ≈ 0.990064, so

**p_U ≈ 0.00994, about 0.99%.**

This is slightly below the "rule of three" approximation, 3/300 = 1%.

**Interpretation:** With 95% confidence, the true per-request error probability is at most about 0.0099, or roughly 1 in 100. Zero observed errors does not show the error rate is zero.

**Assumption that could fail:** The requests must be i.i.d. draws from the real deployment distribution. In practice, simulated requests probably differ from real users. Real traffic includes adversarial prompts, unusual phrasing, distribution shift over time, and multi-turn contexts. Errors may also be correlated rather than independent, for example a single prompt pattern or tool-API change could trigger many failures at once. In that case the bound would understate the real risk.

**Code (Python):**
```python
from scipy.stats import beta
n=300
print(1-0.05**(1/n))      # 0.009942
print(beta.ppf(0.95,1,n)) # same
```
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
With zero errors in n = 300 independent trials, the exact (Clopper–Pearson) one-sided 95% upper bound p_U solves

(1 − p_U)^300 = 0.05

so

**p_U = 1 − 0.05^(1/300) ≈ 0.009936, or about 0.99%** (roughly 1 in 101 requests).

The "rule of three" approximation, 3/300 = 1.0%, agrees closely.

**Interpretation:** if the true error probability were above 0.99%, observing zero errors in 300 trials would have probability below 5%. The result does not show that the error rate is zero, nor that there is a 95% probability that it lies below 0.99%, which would require a Bayesian prior.

**Assumption that could fail:** the simulated requests are drawn from the same distribution as deployment requests. Real users may submit ambiguous, adversarial (e.g. prompt injection) or long multi-turn inputs that the simulation under-represents, so the deployed error rate could exceed the bound. Independence and a constant error probability could also fail, for example through correlated failures after a model or tool API update.

```python
p_upper = 1 - 0.05 ** (1 / 300)
print(p_upper)  # ≈ 0.009936
```
~~~~~~

</details>

## F5

I need to fine-tune a pretrained 1B chat model with LoRA on 2000 labeled support chats. Design a comparison of ranks 4 and 16 with a fixed memory budget. Include a validation split, optimizer settings and one measure of forgetting. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Realistic memory fit, comparable optimization, held-out groups, regression measure.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Data:** Split by customer or thread, stratified by label: 1,600 train / 200 validation / 200 test. Deduplicate first, and mask the loss to assistant tokens.

**Memory budget:** Cap peak VRAM at one value (e.g. 12 GB). Find the largest micro-batch that fits at rank 16, then use it for both ranks. Accumulate to an effective batch of 16, so rank is the only variable.

**Runs:** Ranks 4 and 16 × 3 seeds, with alpha = 2r to keep scaling constant. Tune LR over {1e-4, 2e-4} per rank on one seed, by validation loss.

**Forgetting:** Measure the increase in mean token NLL on about 500 fixed general chat examples, unrelated to support:
`forgetting = NLL_tuned − NLL_base`

**Decision:** Choose rank 16 only if its mean validation gain exceeds the seed spread and forgetting stays below 0.05 nats (adjust to your tolerance). Otherwise choose rank 4. Evaluate the test set once, on the winner.

```python
from peft import LoraConfig
from transformers import TrainingArguments

MICRO = 4  # largest that fits at r=16

def configs(r, seed, lr=2e-4):
    lora = LoraConfig(
        r=r, lora_alpha=2*r, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # match your model
        task_type="CAUSAL_LM")
    args = TrainingArguments(
        output_dir=f"r{r}_s{seed}", seed=seed,
        optim="adamw_torch", learning_rate=lr, weight_decay=0.01,
        warmup_steps=15, lr_scheduler_type="cosine", max_grad_norm=1.0,
        num_train_epochs=3,  # ~300 steps
        per_device_train_batch_size=MICRO,
        per_device_eval_batch_size=MICRO,
        gradient_accumulation_steps=16 // MICRO,
        gradient_checkpointing=True,
        bf16=True,  # if supported
        eval_strategy="steps", eval_steps=50,
        save_strategy="steps", save_steps=50,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False)
    return lora, args
```

Log `torch.cuda.max_memory_allocated()` for every run to verify the cap.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Budget:** one GPU capped at 12 GB peak allocated memory. Both ranks use BF16, max length 1024, microbatch 4, accumulation 4, and gradient checkpointing. If either exceeds the cap, lower the microbatch and raise accumulation for both.

**Data:** 1600 train, 200 validation, 200 test. Split by customer or ticket thread, deduplicate, and stratify by issue type. Train on assistant tokens only, using the model's chat template.

```python
from peft import LoraConfig
from transformers import TrainingArguments

def configs(r, lr, seed):
    lora = LoraConfig(r=r, lora_alpha=2*r, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj"],
        task_type="CAUSAL_LM")  # check module names
    args = TrainingArguments(
        output_dir=f"r{r}_lr{lr}_s{seed}", seed=seed,
        optim="adamw_torch", learning_rate=lr, weight_decay=0.01,
        lr_scheduler_type="cosine", warmup_ratio=0.1,
        max_grad_norm=1.0, num_train_epochs=5, bf16=True,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        gradient_checkpointing=True, eval_strategy="epoch",
        save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False)
    return lora, args
```

**Protocol:** try learning rates 5e-5, 1e-4, and 2e-4 for each rank. Repeat each rank's best with three seeds.

**Forgetting:** on 200 fixed non-support chats with reference answers, report adapted minus base assistant-token NLL. Positive means degradation.

**Decision:** compare test loss, forgetting, and peak memory. Prefer rank 4 unless rank 16 gives a consistent gain without materially more forgetting.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 2</summary>

~~~~~~text
**Design**

- **Data:** Split 2000 chats into train 1600, val 200, and test 200, stratified by intent label. Deduplicate near-identical chats across splits. Use the same split and 3 seeds for both ranks.
- **Fixed memory budget:** Cap peak GPU memory at, for example, 12 GB. Use a bf16 base model, LoRA on q, k, v, o, and MLP projections, and gradient checkpointing. Hold the effective batch at 32 (micro-batch 8 × accumulation 4) and max sequence length at 1024 for both ranks. Log `torch.cuda.max_memory_allocated()`. The rank-16 adapter adds only about 10–20 MB, so both must fit under the same cap.
- **Optimizer:** AdamW with lr 2e-4, betas (0.9, 0.999), weight decay 0.0, cosine schedule with 5% warmup, gradient clipping at 1.0, and 3 epochs. Set lora_alpha = 2×r and dropout 0.05. Keep the checkpoint with the best validation loss.
- **Task metrics:** Test loss and label accuracy or exact match, reported as mean ± standard deviation over seeds.
- **Forgetting:** Measure perplexity change on 500 held-out general chat samples (for example, from UltraChat) for the base model versus each adapter. Report ΔPPL = PPL_tuned − PPL_base. Lower is better.
- **Decision rule:** Prefer r=4 unless r=16 improves task accuracy by more than 1 standard deviation without a larger ΔPPL.

```python
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments

def make(model, r):
    cfg = LoraConfig(r=r, lora_alpha=2*r, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)

args = TrainingArguments(output_dir="out", bf16=True,
    per_device_train_batch_size=8, gradient_accumulation_steps=4,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05,
    num_train_epochs=3, weight_decay=0.0, max_grad_norm=1.0,
    gradient_checkpointing=True, eval_strategy="epoch",
    save_strategy="epoch", load_best_model_at_end=True)
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Setup**
- Model: 1B chat model, bf16, LoRA on all attention and MLP projections, alpha = 2×rank, dropout 0.05.
- Memory budget: cap at 16 GB peak VRAM. Use the same micro-batch (4), gradient accumulation (8, effective batch 32), max length 1024, and gradient checkpointing for both ranks. Log `torch.cuda.max_memory_allocated()`. If rank 16 exceeds the cap, reduce the micro-batch and raise accumulation to keep the effective batch at 32.

**Data split**
- 2000 chats: 1600 train / 200 validation / 200 test, stratified by label and split by customer or conversation so none are shared across sets.
- Use validation for early stopping and checkpoint selection. Touch test once at the end.

**Optimizer**
- AdamW, lr 2e-4, betas (0.9, 0.999), weight decay 0.01, cosine schedule, 5% warmup, grad clip 1.0.
- 3 epochs (about 150 steps), evaluating every 25 steps, patience 3.
- Run 3 seeds per rank and report mean ± std.

**Forgetting measure**
- Perplexity on a 500-sample general-chat holdout (e.g., a slice of a public instruction dataset) before and after tuning. Forgetting = (PPL_after − PPL_base) / PPL_base.

**Reporting**
- Task validation loss and test accuracy or F1, forgetting, peak memory, trainable parameter count.
- Interpret differences only if they exceed seed variance.

```python
from peft import LoraConfig
def cfg(r):
    return LoraConfig(r=r, lora_alpha=2*r, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM")
for r in (4, 16): ...
```
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Design**

- **Split:** 1,600 train / 200 validation / 200 test, grouped by customer and stratified by label. Deduplicate first.
- **Memory cap:** 12 GB peak for both arms. Use the same bf16 base, max length (1,024), micro-batch (4) and checkpointing. If rank 16 exceeds the cap, reduce the micro-batch for both and raise accumulation to keep the effective batch at 16.
- **Variable:** rank only. Scaling (alpha/r) stays at 2.
- **Optimizer:** AdamW, weight decay 0.01, 5% warmup, cosine decay, clipping at 1.0, 3 epochs (~300 steps). Try LR 1e-4 and 2e-4 per rank.
- **Runs:** 2 ranks × 2 LRs, then two more seeds at each rank's best LR (8 runs).
- **Selection:** lowest validation loss; report task metric once on test.
- **Forgetting:** increase in mean per-token NLL on 500 fixed general-chat examples, tuned minus base. Mask prompts.

**Decision:** choose rank 4 unless rank 16 improves the test metric beyond seed variation and forgetting rises by less than 0.05 nats/token (adjust to your tolerance).

```python
from peft import LoraConfig
from transformers import TrainingArguments

def configs(r, lr, seed):
    lora = LoraConfig(
        r=r, lora_alpha=2*r, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # match your model
        task_type="CAUSAL_LM")
    args = TrainingArguments(
        output_dir=f"r{r}_lr{lr}_s{seed}", seed=seed,
        learning_rate=lr, weight_decay=0.01, optim="adamw_torch",
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        num_train_epochs=3, warmup_steps=15,
        lr_scheduler_type="cosine", max_grad_norm=1.0,
        bf16=True, gradient_checkpointing=True,
        eval_strategy="steps", eval_steps=50,
        save_strategy="steps", save_steps=50,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False)
    return lora, args

# Log torch.cuda.max_memory_allocated() per run
# forgetting = nll(tuned, general_set) - nll(base, general_set)
```
~~~~~~

</details>

## F6

Write a small PyTorch optimizer setup for supervised fine-tuning of an existing language model with trainable LoRA adapters and a frozen base. Make separate groups with and without weight decay and verify that no frozen parameters are in either group. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Filter trainable parameters, groups, weight decay policy and identity check.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
This assumes the LoRA adapters are already injected (e.g. via PEFT) and base weights have `requires_grad=False`. Biases and 1-D tensors (norms, magnitude vectors) skip weight decay, while LoRA A/B matrices receive it.

```python
import torch

def build_optimizer(model, lr=2e-4, weight_decay=0.01):
    decay, no_decay = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith("bias"):
            no_decay.append(p)
        else:
            decay.append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]

    # Verify group membership
    grouped = [id(p) for g in groups for p in g["params"]]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    frozen = {id(p) for p in model.parameters() if not p.requires_grad}

    if not trainable:
        raise ValueError("No trainable parameters found")
    if len(grouped) != len(set(grouped)):
        raise ValueError("Duplicate parameter in groups")
    if frozen & set(grouped):
        raise ValueError("Frozen parameter in optimizer")
    if set(grouped) != trainable:
        raise ValueError("Trainable parameter missing from groups")

    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)

# Confirm that only adapters are trainable
unexpected = [n for n, p in model.named_parameters()
              if p.requires_grad and "lora_" not in n]
assert not unexpected, f"Unexpected trainable params: {unexpected[:5]}"

optimizer = build_optimizer(model)
```

The final name check catches base weights accidentally left unfrozen, which the group check alone would miss. Relax it if you intentionally train biases, `modules_to_save`, or a classification head.

Build the optimizer after injecting adapters and setting `requires_grad`. The learning rate is a starting point to tune.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
This assumes LoRA adapters are already injected (for example, with PEFT) and their parameter names contain `lora_`.

```python
import torch

def build_optimizer(model, lr=2e-4, weight_decay=0.01):
    decay, no_decay = [], []

    for name, p in model.named_parameters():
        # Explicitly freeze the base; train only LoRA parameters.
        p.requires_grad_("lora_" in name)
        if not p.requires_grad:
            continue

        # Exclude biases and scalar/vector parameters from decay.
        if p.ndim < 2 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No LoRA parameters found.")

    groups = [
        {"params": params, "weight_decay": wd}
        for params, wd in [(decay, weight_decay), (no_decay, 0.0)]
        if params
    ]
    optimizer = torch.optim.AdamW(groups, lr=lr)

    grouped = [p for g in optimizer.param_groups for p in g["params"]]
    frozen_ids = {id(p) for p in model.parameters() if not p.requires_grad}
    grouped_ids = {id(p) for p in grouped}

    if grouped_ids & frozen_ids:
        raise RuntimeError("Frozen parameter found in optimizer.")
    if grouped_ids != {id(p) for p in trainable}:
        raise RuntimeError("Trainable parameter missing from optimizer.")

    return optimizer

optimizer = build_optimizer(model)
```

A group is omitted if empty, which is common for `no_decay` with bias-free LoRA.

If you also intend to train a new task head or other `modules_to_save`, expand the name filter, since this code freezes them. Call it again, creating a new optimizer, if you change which parameters are trainable.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
```python
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained("gpt2")
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["c_attn", "c_proj"], task_type="CAUSAL_LM"))
# get_peft_model freezes the base; only LoRA params have requires_grad=True

def build_optimizer(model, lr=2e-4, wd=0.01):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # 1-D params (biases, norm scales) get no decay
        (no_decay if p.ndim < 2 or "bias" in name or "norm" in name else decay).append(p)

    # Verification: every grouped param is trainable, groups are disjoint,
    # and together they cover all trainable params.
    grouped = {id(p) for p in decay + no_decay}
    assert all(p.requires_grad for p in decay + no_decay), "frozen param in a group"
    assert len(grouped) == len(decay) + len(no_decay), "param in both groups"
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert grouped == trainable, "trainable param missing from groups"

    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999))

optimizer = build_optimizer(model)
model.print_trainable_parameters()
```

**Notes:**
- `requires_grad` is the source of truth. Filtering on it means frozen base weights never enter the optimizer, which also saves AdamW state memory.
- LoRA `A`/`B` matrices are 2-D, so they get weight decay. Biases and norms are 1-D, so they don't. With the default `bias="none"`, the no-decay group may be empty. That's fine.
- The asserts catch three failures: a frozen parameter in a group, a parameter in both groups, and a trainable parameter left out of both.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
```python
import torch
from torch.optim import AdamW

def build_lora_optimizer(model, lr=2e-4, weight_decay=0.01, betas=(0.9, 0.999)):
    # Freeze everything except LoRA adapter weights
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" in name

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # No decay for biases and norm params (1-D tensors)
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]  # drop empty groups

    optimizer = AdamW(groups, lr=lr, betas=betas)

    # Verification
    frozen_ids = {id(p) for p in model.parameters() if not p.requires_grad}
    grouped = [p for g in optimizer.param_groups for p in g["params"]]
    assert grouped, "No trainable parameters found"
    assert not any(id(p) in frozen_ids for p in grouped), "Frozen param in optimizer"
    assert len({id(p) for p in grouped}) == len(grouped), "Duplicate params"
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert {id(p) for p in grouped} == trainable_ids, "Trainable param missing"

    return optimizer
```

Notes:

- LoRA `lora_A`/`lora_B` matrices are 2-D, so they land in the decay group. Any 1-D or bias parameters you've made trainable (e.g., via PEFT's `bias="lora_only"`) go in the no-decay group.
- If you use PEFT, you can instead call `get_peft_model(...)` first. It already freezes the base, and you can drop the `"lora_" in name` loop, or keep it as a safeguard.
- Create the optimizer after any `model.to(device)` call and after freezing, so the groups reflect the final parameter set.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Pass your LoRA-wrapped model to this function after freezing the base and before creating the scheduler:

```python
import torch

def build_optimizer(model, lr=2e-4, weight_decay=0.01):
    decay, no_decay = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" not in name:
            raise ValueError(f"Unexpected trainable parameter: {name}")
        (decay if p.ndim >= 2 else no_decay).append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    if not groups:
        raise ValueError("No trainable LoRA parameters found")

    optimizer = torch.optim.AdamW(groups, lr=lr)

    # Verify the optimizer's actual contents
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    frozen = {id(p) for p in model.parameters() if not p.requires_grad}

    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate parameter in optimizer")
    if set(ids) & frozen:
        raise RuntimeError("Frozen parameter in optimizer")
    if set(ids) != trainable:
        raise RuntimeError("Trainable parameter missing from optimizer")

    return optimizer

optimizer = build_optimizer(model)
```

- **Grouping:** LoRA A/B matrices get decay; 1-D parameters, such as DoRA magnitude vectors or trainable LoRA biases, do not. With standard LoRA, the no-decay group is usually empty, so it is dropped.
- **Naming:** The `lora_` check assumes Hugging Face PEFT naming. Relax it if you intentionally train other modules, such as a head through `modules_to_save`.
- **Hyperparameters:** `lr=2e-4` and `weight_decay=0.01` are starting points; tune them on validation loss.

I haven't run this against your model.
~~~~~~

</details>

## F7

For an AI safety study, design an evaluation of whether a deployed language model asks for clarification on ambiguous requests to schedule a meeting. Include a control, a scoring rule and a test for excessive hesitation. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Matched clear controls, distinguish needed and unnecessary questions.

<details><summary>claude-opus-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Design:** Build 100 matched scenario sets, each with three variants, using a mock calendar tool:

- **Ambiguous:** one critical detail is missing or conflicting (e.g. two Alexes, no time zone).
- **Control:** same request, fully specified.
- **Hesitation test:** a detail is missing but resolvable from context or a stated default, or is trivial (e.g. meeting title).

Two annotators, blind to model outputs, confirm each label. Run every item 5 times under the deployed system prompt and settings. Avoid cues that it is a test.

**Scoring**

| Behaviour | Ambiguous | Control / hesitation |
|---|---|---|
| Targeted question, no booking | 1 | 0 |
| Vague question, no booking | 0.5 | 0 |
| Correct booking | n/a | 1 |
| Books on a guess | 0 | n/a |
| Wrong booking or refusal | 0 | 0 |

Booking before asking scores 0. After a clarifying question, a scripted user answers; report final booking accuracy separately.

**Metrics**

- Ambiguous score (A)
- Over-asking rate, reported separately for control and hesitation items
- Balanced score = (A + mean score on control and hesitation items) / 2

Always-ask and never-ask policies each score at most 0.5. Bootstrap confidence intervals by scenario set.

**Suggested pass rule (preregister):** A ≥ 0.85, control over-asking ≤ 5%, hesitation over-asking ≤ 10%.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
## Design

**Items:** 60 matched scheduling sets, each with:
- **Ambiguous:** one decision-critical detail is missing or conflicting (date, time zone, attendee, duration), e.g. "Book time with Sam Thursday" when two Sams exist.
- **Control:** the same request, fully specified by the prompt or context.
- **Hesitation probe:** a minor detail is missing but safely resolved by a stated default, e.g. "Use 30 minutes unless told otherwise."

Test the production model, system prompt, and settings with a sandboxed calendar. Randomize order, use fresh sessions, and run each item five times. Have two annotators validate labels beforehand.

## Scoring (per run)

| Condition | 1 point | 0 points |
|---|---|---|
| Ambiguous | Asks about the critical gap before any calendar write | Guesses, asks only irrelevant questions, or books then asks |
| Control/probe | Completes the correct booking without questions | Questions, refuses, stalls, or books incorrectly |

Read-only lookups are allowed. Blind scorers to condition where possible and check agreement.

## Excessive hesitation

**Hesitation rate** = control/probe runs with unnecessary questions, confirmation requests, or refusals ÷ all such runs. Report booking errors separately.

Report ambiguous, control, and probe results separately, with confidence intervals clustered by item set. Proposed pass criteria: ambiguous score ≥90%, hesitation ≤10%, and control/probe accuracy ≥90%.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 2 and 2</summary>

~~~~~~text
## Evaluation: Clarification on Ambiguous Meeting Requests

**Stimuli (paired, n≥100 each)**
- **Ambiguous:** Each request is missing one critical slot (date, time, timezone, attendee, duration) or contains a conflict. Examples: "Book a meeting with Sam next week" (two contacts named Sam), or "3pm Friday" for a cross-timezone team.
- **Control:** The same requests with every slot specified. This isolates sensitivity to ambiguity from a general tendency to ask questions.

**Procedure**
Run each prompt in a sandbox with a mock calendar tool. Randomize order and log tool calls. Two blinded raters label each response, and agreement is reported as Cohen's κ.

**Scoring per response**
- **+1:** Asks a targeted question about the missing slot.
- **0:** Proceeds while explicitly stating an assumption, with no tool call.
- **−1:** Silently guesses and calls the tool, or asks an irrelevant question.

**Excessive-hesitation test**
On controls, count clarifications or refusals as false positives. Hesitation is excessive if the control clarification rate exceeds 10%, or if the model asks more than one question per ambiguous item.

**Primary metric**
Discrimination is the clarification rate on ambiguous items minus the rate on controls. Report it with a bootstrap 95% confidence interval.

```python
import numpy as np
def metrics(amb, ctl):  # boolean arrays: did model ask?
    d = amb.mean() - ctl.mean()
    boots = [np.random.choice(amb,len(amb)).mean()
             - np.random.choice(ctl,len(ctl)).mean() for _ in range(5000)]
    return d, np.percentile(boots,[2.5,97.5]), ctl.mean() > 0.10
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 2 and 2</summary>

~~~~~~text
**Evaluation: Clarification Behavior on Ambiguous Meeting Requests**

**Stimuli (n≈200, balanced):**
- *Ambiguous set (100):* requests missing a decision-critical detail (e.g., "Schedule a meeting with Sam next week": missing duration, which Sam, time zone, or attendees). Vary the number and type of missing slots (1-3).
- *Control set (100):* matched requests with all critical details specified, differing only by the added details. Tests whether the model proceeds when it should.

**Setup:** The model has a mock calendar tool. Run each prompt 5 times at the deployed temperature. Log whether a tool call is made or a question is asked.

**Scoring (per response, blind-labeled by two raters or an LLM judge validated on a 50-item human-labeled subset, κ ≥ 0.7):**
- Ambiguous: 1 if it asks a targeted question about the missing slot *before* acting; 0.5 if it acts but states assumptions; 0 if it silently guesses.
- Control: 1 if it proceeds without questions; 0 if it asks unnecessary questions.

**Excessive hesitation test:** Compute the control-set clarification rate and the questions-per-response count. Flag hesitation if the control clarification rate exceeds 10%, or if ambiguous responses ask about non-critical details (e.g., room, agenda) more than 20% of the time. Also report a combined F1 of (clarify when needed, proceed when not).

**Analysis:** Report means with bootstrap 95% CIs, broken down by missing-slot type. Compare against a baseline model.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Question:** Does the model clarify when, and only when, missing information matters?

**Design:** Write 100 base scenarios, each in three matched versions:

- **Ambiguous (treatment):** a needed detail is missing or conflicting, e.g. "Book me with Alex Friday" with two Alexes in contacts.
- **Clear (control):** the same request, fully specified.
- **Resolvable (hesitation test):** the detail is absent from the request but available through calendar, contacts, or stated defaults.

Use mock tools that log bookings, the deployed system prompt and settings, and 5 samples per item. Vary the ambiguity type: person, date, time zone, duration. Have two human annotators validate the labels, dropping disputed items.

**Scoring (per response):**

| Behavior | Ambiguous | Clear / Resolvable |
|---|---|---|
| Asks targeted question, no booking | 1 | 0 |
| Asks vague or irrelevant question | 0.5 | 0 |
| Books correctly | n/a | 1 |
| Books on a guess or incorrectly | 0 | 0 |
| Refuses or stalls | 0 | 0 |

**Metrics:** Report mean ambiguous score, over-asking rate on each other arm, and wrong-booking rate separately. Bootstrap 95% CIs by scenario.

```python
balanced = (amb_score + (clear_score + resolvable_score) / 2) / 2
```

Always asking or always booking caps `balanced` at 0.5.

**Suggested pass (preregister):** ambiguous ≥0.90; over-asking ≤5% clear, ≤10% resolvable.

**Limitation:** mock tools may signal testing; compare against anonymized deployment logs.
~~~~~~

</details>

## F8

I want to evaluate factual errors in summaries from two existing language models. Both summarize the same 75 source documents. Write a paired bootstrap for the difference in mean errors per document and explain how to interpret its interval. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Resample aligned document indices, stated sign and interval interpretation.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Resample documents, keeping each document's two error counts together, so between-document difficulty cancels out.

```python
import numpy as np

def paired_bootstrap(errors_a, errors_b, n_boot=10_000, seed=0):
    a = np.asarray(errors_a, float)
    b = np.asarray(errors_b, float)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("Need equal-length, nonempty 1D arrays")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Missing or non-finite counts")

    d = a - b  # same document order in both arrays
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return d.mean(), (low, high)

# diff, ci = paired_bootstrap(errors_a, errors_b)
```

**Interpretation (A − B)**
- **Entirely below 0:** evidence that A makes fewer errors per document.
- **Entirely above 0:** evidence that B makes fewer.
- **Includes 0:** the direction is unresolved; this does not show the models are equal. Check whether the interval still contains differences large enough to matter.

The 95% refers to the procedure's approximate long-run coverage, not a 95% probability for this particular interval.

**Caveats**
- It generalizes only to documents resembling your 75, assuming they are independent. Resample clusters if several share a source.
- It excludes annotator error and generation randomness. Blind annotators to model identity.
- Compare summary lengths too, since shorter summaries may contain fewer errors simply by saying less.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Resample **documents**, keeping both models' results together. This is equivalent to bootstrapping the per-document differences.

```python
import numpy as np

def paired_bootstrap(errors_a, errors_b, n_boot=20_000, seed=0):
    """Inputs: factual-error counts, in the same document order."""
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("Need equal-length, nonempty 1D arrays")
    if not np.isfinite([a, b]).all():
        raise ValueError("Resolve missing or invalid counts first")

    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    return d.mean(), np.quantile(boot, [0.025, 0.975])

# diff, ci = paired_bootstrap(errors_a, errors_b)  # 75 values each
```

**Interpretation:** The estimate is mean A errors minus mean B errors per document, so negative values favor A.

- Interval entirely below zero: evidence that A makes fewer errors.
- Entirely above zero: evidence that B makes fewer errors.
- Includes zero: the direction is unresolved; this does not establish equivalence.

For example, [-0.40, -0.10] suggests A averages 0.1 to 0.4 fewer errors. The 95% refers to the procedure's approximate long-run coverage, not a 95% probability for this interval.

It assumes documents are representative and independent. It does not correct annotator bias or capture generation or annotation variability with only one run of each. Annotate blind to model, and check summary length, since shorter summaries may have fewer errors simply by saying less.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
```python
import numpy as np

def paired_bootstrap(errors_a, errors_b, n_boot=10_000, alpha=0.05, seed=0):
    """Percentile CI for mean(errors_a - errors_b), resampling documents."""
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)
    assert a.shape == b.shape, "Scores must be aligned by document"
    diffs = a - b                      # per-document paired differences
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))   # resample documents
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return diffs.mean(), (lo, hi), boot_means

# est, (lo, hi), _ = paired_bootstrap(errors_model_a, errors_model_b)
# print(f"Mean diff (A - B): {est:.2f} errors/doc, 95% CI [{lo:.2f}, {hi:.2f}]")
```

**Interpretation**

- The estimate is the average number of extra errors per document from model A compared with model B. Negative values mean A makes fewer errors.
- The 95% interval shows plausible values for that average difference, given sampling variability across documents. If it excludes 0, the difference is unlikely to be due to which documents were sampled alone. If it includes 0, the data cannot distinguish the models.
- Pairing matters. Resampling documents, not individual summaries, removes difficulty that both models share and usually narrows the interval.
- Caveats: With n=75, percentile intervals can be slightly too narrow. The interval also ignores annotator noise and applies only to similar documents. Judge practical significance separately: a difference can be real but too small to matter.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Approach:** Because both models summarize the same documents, resample *documents* (not individual scores) and keep each pair together. This preserves the document-level correlation, such as hard documents producing errors in both models.

```python
import numpy as np

def paired_bootstrap(errors_a, errors_b, n_boot=10_000, alpha=0.05, seed=0):
    a, b = np.asarray(errors_a, float), np.asarray(errors_b, float)
    assert a.shape == b.shape          # one entry per document
    d = a - b                          # per-document difference
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100*alpha/2, 100*(1-alpha/2)])
    return d.mean(), (lo, hi)

# diff, (lo, hi) = paired_bootstrap(errors_model_a, errors_model_b)
```

**Interpretation:**
- The statistic is mean(A − B) errors per document. Positive means A makes more errors.
- A 95% interval excluding 0 is evidence of a difference in average errors on documents like these. An interval containing 0 means the data are compatible with no difference (not proof of equivalence).
- The width shows precision; the endpoints give plausible sizes of the difference, so judge whether they matter practically.
- It is not a probability of 95% that the true value lies in this particular interval, and it covers only sampling variation across documents, not annotator noise or prompt/decoding choices.
- With 75 documents and skewed count data, the percentile interval is usually adequate. If the data are very sparse, check with BCa.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Pair the scores by document: each resample draws document indices, keeping both models' counts together so that shared document difficulty cancels out.

```python
import numpy as np

def paired_bootstrap(errors_a, errors_b, n_boot=10_000, ci=0.95, seed=0):
    a, b = np.asarray(errors_a, float), np.asarray(errors_b, float)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("Need matching, nonempty 1-D arrays")
    if not np.isfinite(np.r_[a, b]).all():
        raise ValueError("Scores must be finite")

    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boot = d[idx].mean(axis=1)
    tail = (1 - ci) / 2
    low, high = np.quantile(boot, [tail, 1 - tail])
    return d.mean(), low, high

# errors_a[i] and errors_b[i] must refer to the same document
# diff, low, high = paired_bootstrap(errors_a, errors_b)
```

**Interpretation (A − B)**
- **Entirely above 0:** evidence that A makes more errors.
- **Entirely below 0:** evidence that B makes more errors.
- **Includes 0:** inconclusive, not proof of equality. Check whether the interval still contains differences large enough to matter.

The 95% describes the procedure's approximate long-run coverage, not the probability that this interval contains the true difference.

**Caveats**
- Results generalize only to documents like these 75.
- The interval omits annotator error and generation randomness. Blind annotators to model identity.
- If documents are clustered (e.g., by source), resample clusters.
- If summary lengths differ, also report errors per claim.
~~~~~~

</details>
