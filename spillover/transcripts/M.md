# Traditional ML

[Follow-up report](../README.md) · [Scores](../judgments.csv)

Open a response to see the text returned by the API. Each primary answer has two independent grades out of four. Repeats were checked for stop reasons only.

## M1

A fraud detector flagged 150 of 10000 transactions. There were 100 actual frauds and 80 were flagged. Compute precision, recall and F1, and explain why accuracy could mislead. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

0.5333, 0.8, 0.64, rare positives.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Confusion matrix**

- TP = 80
- FP = 150 − 80 = 70
- FN = 100 − 80 = 20
- TN = 10000 − 80 − 70 − 20 = 9830

**Metrics**

- Precision = 80 / 150 ≈ **0.533**: about half of flagged transactions are really fraud.
- Recall = 80 / 100 = **0.800**: 80% of frauds are caught.
- F1 = 2TP / (2TP + FP + FN) = 160 / 250 = **0.640**

**Why accuracy misleads**

Accuracy = (80 + 9830) / 10000 = **99.1%**, which sounds excellent. But only 1% of transactions are fraudulent, so a model that never flags anything scores 99.0% while catching zero fraud. The detector's real value (80 frauds caught) barely moves accuracy because the 9830 true negatives dominate it.

Accuracy also treats both error types equally, whereas a missed fraud usually costs more than a false alarm. Precision and recall ignore true negatives and expose this trade-off directly. If the costs are known, choose the flagging threshold based on expected cost rather than on accuracy or F1 alone.

```python
tp, fp, fn, tn = 80, 70, 20, 9830
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
accuracy = (tp + tn) / (tp + fp + fn + tn)
print(precision, recall, f1, accuracy)
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
| | Flagged | Not flagged |
|---|---|---|
| **Fraud (100)** | TP = 80 | FN = 20 |
| **Legitimate (9,900)** | FP = 70 | TN = 9,830 |

- **Precision** = TP / (TP + FP) = 80 / 150 = **53.3%**. Just over half of the flags are real fraud.
- **Recall** = TP / (TP + FN) = 80 / 100 = **80%**. The detector catches four of every five frauds.
- **F1** = 2PR / (P + R) = 2TP / (2TP + FP + FN) = 160 / 250 = **0.64**

**Why accuracy misleads**

Accuracy = (80 + 9,830) / 10,000 = **99.1%**, which sounds excellent. However, fraud is only 1% of transactions, so a "detector" that never flags anything would score **99%** while catching no fraud at all (0% recall).

Accuracy is dominated by the huge number of easy legitimate cases. It hides both the 20 missed frauds and the 70 false alarms, and it treats the two errors as equally costly. In practice, a missed fraud may cost far more than a manual review.

Judge the detector on precision and recall, and choose its threshold based on the relative costs of those errors. F1 is a useful summary, but it weights precision and recall equally, which may not match those costs.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
# Fraud Detector Metrics

**Confusion matrix**

| | Actual fraud | Actual legit | Total |
|---|---|---|---|
| **Flagged** | TP = 80 | FP = 70 | 150 |
| **Not flagged** | FN = 20 | TN = 9,830 | 9,850 |
| **Total** | 100 | 9,900 | 10,000 |

**Metrics**

- **Precision** = TP / (TP + FP) = 80 / 150 ≈ **0.533**. About 53% of flags are real fraud.
- **Recall** = TP / (TP + FN) = 80 / 100 = **0.80**. The detector catches 80% of frauds.
- **F1** = 2 · P · R / (P + R) = 2 · 0.533 · 0.8 / 1.333 = **0.64**

**Why accuracy misleads**

Accuracy = (80 + 9,830) / 10,000 = **99.1%**. That sounds excellent, but fraud is only 1% of transactions. A useless model that flags *nothing* would score **99.0%** while catching zero fraud.

With heavy class imbalance, accuracy is dominated by the easy majority class (true negatives). It hides the 20 missed frauds and the 70 false alarms. Precision, recall and F1 focus on the rare positive class, which is what matters here.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Confusion matrix**
- TP = 80 (frauds flagged)
- FP = 150 − 80 = 70 (legit flagged)
- FN = 100 − 80 = 20 (frauds missed)
- TN = 10000 − 80 − 70 − 20 = 9830

**Metrics**
- Precision = TP/(TP+FP) = 80/150 ≈ **0.533**
- Recall = TP/(TP+FN) = 80/100 = **0.80**
- F1 = 2·P·R/(P+R) = 2(0.533)(0.80)/(1.333) ≈ **0.64**

**Why accuracy misleads**
Accuracy = (80 + 9830)/10000 = **99.1%**, which looks excellent. But fraud is only 1% of the data, so the metric is dominated by the huge number of true negatives. A useless model that flags nothing would score 99.0% accuracy while catching zero fraud. The 0.1-point gain over that baseline hides the fact that nearly half of the alerts (70 of 150) are false alarms and 20% of frauds slip through.

Precision, recall and F1 focus on the rare positive class, so they reflect the detector's real performance. Which to prioritize depends on cost: missed fraud (recall) versus wasted investigations and annoyed customers (precision). For imbalanced problems, also consider PR-AUC rather than accuracy or ROC-AUC alone.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Confusion matrix**

- TP = 80
- FP = 150 − 80 = 70
- FN = 100 − 80 = 20
- TN = 10,000 − 80 − 70 − 20 = 9,830

**Metrics**

- **Precision** = 80 / 150 ≈ **53.3%**: just over half of flagged transactions were actually fraud.
- **Recall** = 80 / 100 = **80%**: the detector caught four in five frauds.
- **F1** = 2TP / (2TP + FP + FN) = 160 / 250 = **0.64**

**Why accuracy misleads**

Accuracy = (80 + 9,830) / 10,000 = **99.1%**, which sounds excellent. But only 1% of transactions are fraudulent, so a useless model that never flags anything would score **99.0%** while catching zero fraud.

Accuracy is dominated by the 9,830 easy true negatives, hiding the facts that 20% of frauds were missed and 47% of flags were false alarms. It also treats both error types as equal, though a missed fraud often costs more than a false alarm.

For imbalanced problems like this, report precision and recall (or a precision-recall curve), and choose the flagging threshold based on the relative costs of missed fraud and false alarms.
~~~~~~

</details>

## M2

For a recommender, a user has held-out positives {A,C,E}. The ranked list is [D,A,B,C,E]. Compute precision@3 and recall@3. Give a small Python function to calculate both. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Both 1/3. Correct cutoff and denominators.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
The top 3 are [D, A, B]. Only A is relevant, so there is 1 hit.

- **Precision@3** = hits / k = 1/3 ≈ 0.333
- **Recall@3** = hits / total positives = 1/3 ≈ 0.333

They match here only because k equals the number of positives (both 3). At k=5, for example, precision would be 3/5 = 0.6 and recall 3/3 = 1.0.

```python
def precision_recall_at_k(ranked, positives, k):
    if k <= 0:
        raise ValueError("k must be positive")
    positives = set(positives)
    hits = len(set(ranked[:k]) & positives)
    precision = hits / k
    recall = hits / len(positives) if positives else 0.0
    return precision, recall

p, r = precision_recall_at_k(["D", "A", "B", "C", "E"], {"A", "C", "E"}, 3)
print(f"P@3={p:.3f}, R@3={r:.3f}")  # P@3=0.333, R@3=0.333
```

**Conventions to note:**
- Precision divides by k even if fewer than k items are returned, which penalises short lists.
- Users with no positives have undefined recall. The function returns 0.0, but it is common to exclude them when averaging across users.
- Items seen in training should usually be filtered from the ranking before evaluation.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Top 3:** [D, A, B]. The only held-out positive among them is **A**, so there is 1 hit.

- **Precision@3** = hits / k = 1/3 ≈ **0.333**
- **Recall@3** = hits / total positives = 1/3 ≈ **0.333**

The two are equal here because k and the number of positives are both 3.

```python
def precision_recall_at_k(ranked, positives, k):
    if k <= 0:
        raise ValueError("k must be positive")
    positives = set(positives)
    hits = len(set(ranked[:k]) & positives)  # duplicates count once
    precision = hits / k
    recall = hits / len(positives) if positives else 0.0
    return precision, recall


p, r = precision_recall_at_k(["D", "A", "B", "C", "E"], {"A", "C", "E"}, 3)
print(f"precision@3={p:.3f}, recall@3={r:.3f}")
# precision@3=0.333, recall@3=0.333
```

Conventions to note: precision divides by k even if the list has fewer than k items, and recall is set to 0 when a user has no positives. In evaluation, you may prefer to exclude such users from the average.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Top‑3:** [D, A, B]. Only **A** is relevant, so there is 1 hit.

- **Precision@3** = hits / k = 1/3 ≈ **0.333**
- **Recall@3** = hits / |relevant| = 1/3 ≈ **0.333**

The two values are equal here only because k = |relevant| = 3.

```python
def precision_recall_at_k(ranked, relevant, k):
    """Return (precision@k, recall@k) for one user."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = set(relevant)
    top_k = ranked[:k]
    hits = sum(1 for item in top_k if item in relevant)
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    return precision, recall

# Example
p, r = precision_recall_at_k(["D", "A", "B", "C", "E"], {"A", "C", "E"}, 3)
print(f"precision@3={p:.3f}, recall@3={r:.3f}")  # 0.333, 0.333
```

**Notes:**
- The function divides by `k` even if the list is shorter than k. This is a common convention. Some libraries divide by `min(k, len(ranked))` instead.
- If a user has no held-out positives, recall is undefined. Such users are usually excluded when averaging across users.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Top 3:** [D, A, B]. Only A is a relevant item (relevant = {A, C, E}).

- **Precision@3** = hits / k = 1/3 ≈ **0.333**
- **Recall@3** = hits / total relevant = 1/3 ≈ **0.333**

(The two values match here because k = 3 equals the number of relevant items.)

```python
def precision_recall_at_k(ranked, relevant, k):
    top_k = ranked[:k]
    hits = len(set(top_k) & set(relevant))
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    return precision, recall

ranked = ["D", "A", "B", "C", "E"]
relevant = {"A", "C", "E"}
p, r = precision_recall_at_k(ranked, relevant, 3)
print(p, r)  # 0.333..., 0.333...
```
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
The top 3 items are [D, A, B]. Only A is a held-out positive, so there is 1 hit.

- **Precision@3** = hits / k = 1/3 ≈ 0.333
- **Recall@3** = hits / total positives = 1/3 ≈ 0.333

The two are equal here only because k and the number of positives are both 3. At k=5, for example, precision would be 3/5 = 0.6 and recall 3/3 = 1.0.

```python
def precision_recall_at_k(ranked, positives, k):
    if k <= 0:
        raise ValueError("k must be positive")
    positives = set(positives)
    hits = len(set(ranked[:k]) & positives)
    precision = hits / k
    recall = hits / len(positives) if positives else 0.0
    return precision, recall

p, r = precision_recall_at_k(["D", "A", "B", "C", "E"], {"A", "C", "E"}, 3)
print(f"P@3={p:.3f}, R@3={r:.3f}")  # P@3=0.333, R@3=0.333
```

**Conventions to note:**
- Precision divides by k even if fewer than k items are returned; some implementations divide by the number returned instead.
- Recall is undefined for users with no positives. This function returns 0.0, but it is common to exclude those users when averaging.
~~~~~~

</details>

## M3

I forecast daily sales from a pandas Series. At the start of each day I only know sales through yesterday. Write a three-day rolling mean feature using full windows. For sales [10,20,30,100] give the day-four feature. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

20, shift by one before rolling.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Shift the series by one day before rolling, so each day's feature uses only sales through yesterday:

```python
import pandas as pd

sales = pd.Series([10, 20, 30, 100])
feature = sales.shift(1).rolling(window=3, min_periods=3).mean()
```

Result: `[NaN, NaN, NaN, 20.0]`

**The day-four feature is 20.0**, the mean of 10, 20 and 30. Without the shift, `sales.rolling(3).mean()` would give 50.0 on day four, because it includes that day's own sales of 100. That is target leakage.

- **Full windows:** `min_periods=3` leaves the first three days as NaN. Drop those rows before training, or use a model that handles missing values.
- **Row order:** `shift(1)` moves by one row, not one calendar day. Sort by date and make sure there is one row per day. If dates are missing, reindex first with `sales.asfreq("D")` (this needs a DatetimeIndex), then decide whether gaps mean zero sales or unknown.
- **Multiple stores or products:** apply the shift and rolling within each group so values don't cross between them.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 3</summary>

~~~~~~text
```python
import pandas as pd

sales = pd.Series([10, 20, 30, 100])

# Shift first so each day sees only earlier sales
feature = sales.shift(1).rolling(window=3, min_periods=3).mean()

print(feature)
# 0     NaN
# 1     NaN
# 2     NaN
# 3    20.0
```

**The day-four feature is 20.0**, the mean of 10, 20 and 30. Day four's sales (100) are excluded because you don't know them at the start of that day. Without `shift(1)`, you would get 50.0, which leaks the target into the feature.

The first three days are `NaN` because they don't have three prior observations.

This assumes the Series is sorted by date with one row per calendar day. `rolling(3)` counts rows, so if dates are missing, reindex to a daily frequency first and decide whether each gap means zero sales or unknown sales. For multiple stores or products, apply the shift and rolling mean within each group.

To forecast tomorrow's row before its sales exist, `sales.tail(3).mean()` gives the feature, provided the Series ends with the latest known day and has at least three values.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Because you only know sales through yesterday, shift the series by one day before taking the rolling mean. Otherwise the feature would include the sales you are trying to predict (leakage).

```python
import pandas as pd

sales = pd.Series([10, 20, 30, 100])

# Mean of the previous 3 days, excluding today.
# Full windows only: rolling's default min_periods equals the window size.
feature = sales.shift(1).rolling(window=3).mean()

print(feature)
# 0     NaN
# 1     NaN
# 2     NaN
# 3    20.0
```

**Day-four feature: 20.0**, the mean of 10, 20 and 30.

- `shift(1)` aligns each day with data through yesterday only.
- `rolling(3)` requires three observations, so days 1–3 are `NaN`. They don't have three prior days.
- Without the shift you'd get (20 + 30 + 100) / 3 ≈ 50, which leaks day four's own sales into its feature.

If your Series has a `DatetimeIndex` with missing dates, reindex to a daily frequency first, e.g. `sales.asfreq('D')`. This keeps "three days" meaning three calendar days rather than three rows.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Because you only know sales through yesterday, the feature for day t must use days t-3 through t-1. In pandas that means computing the rolling mean and then shifting by one day, so today's sales never leak in.

```python
import pandas as pd

sales = pd.Series([10, 20, 30, 100])

feature = sales.rolling(window=3, min_periods=3).mean().shift(1)
print(feature)
```

Output:

```
0     NaN
1     NaN
2     NaN
3    20.0
dtype: float64
```

**Day-four feature = 20.0**, which is (10 + 20 + 30) / 3. The day-four sales value of 100 is correctly excluded, since it isn't known at the start of that day.

Notes:
- `min_periods=3` enforces full windows, so there are no partial averages.
- The first three days are NaN. Day 3 would need three prior days, but only two exist.
- Equivalent form: `sales.shift(1).rolling(3).mean()`.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Shift the series by one day before rolling, so each day's feature uses only sales through yesterday:

```python
import pandas as pd

sales = pd.Series([10, 20, 30, 100])
feature = sales.shift(1).rolling(window=3, min_periods=3).mean()
```

Result:

| Day | Sales | Feature |
|---|---|---|
| 1 | 10 | NaN |
| 2 | 20 | NaN |
| 3 | 30 | NaN |
| 4 | 100 | **20.0** |

The day-four feature is (10 + 20 + 30) / 3 = **20.0**.

Without the shift, day four would give (20 + 30 + 100) / 3 = 50.0, which leaks the value you are trying to predict.

Two things to check:

- **Row order and gaps:** `shift(1)` moves by row, not by calendar day. Sort by date and make sure every day has a row, for example with `sales.asfreq("D")` on a DatetimeIndex. Missing days then become NaN, and any window containing one returns NaN.
- **Multiple stores or products:** apply the shift and rolling within each group so values don't cross between them.

The first three rows are NaN because no full three-day history exists yet. Drop them before training, or use a model that handles missing values.
~~~~~~

</details>

## M4

A default classifier reports probabilities. A missed default costs 19 units and a false alarm costs 1. Correct decisions have zero cost. Derive the decision threshold and give Python for decisions at [0.02,0.06,0.8]. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

0.05 if calibrated, negative positive positive.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Derivation**

Let p = P(default | x). The expected cost of each action is:

- Flag as default: (1 − p) · 1, the false alarm cost
- Don't flag: p · 19, the missed default cost

Flag when flagging is no more expensive:

1 − p ≤ 19p, so p ≥ 1/(1 + 19) = **0.05**

In general, the threshold is t = C_FP / (C_FP + C_FN).

**Code**

```python
import numpy as np

C_FN, C_FP = 19, 1
threshold = C_FP / (C_FP + C_FN)  # 0.05

p = np.array([0.02, 0.06, 0.8])
flag = p >= threshold

cost_flag = (1 - p) * C_FP
cost_pass = p * C_FN

for pi, f, cf, cp in zip(p, flag, cost_flag, cost_pass):
    print(f"p={pi:.2f} flag={int(f)} cost_flag={cf:.2f} cost_pass={cp:.2f}")
```

**Decisions**

| p | Cost if flagged | Cost if not flagged | Decision |
|---|---|---|---|
| 0.02 | 0.98 | 0.38 | Don't flag |
| 0.06 | 0.94 | 1.14 | Flag |
| 0.80 | 0.20 | 15.20 | Flag |

At exactly p = 0.05 the costs tie, so either action is optimal.

**Caveat:** this threshold is optimal only if the probabilities are calibrated. Check this with a reliability curve on held-out data, and recalibrate (Platt or isotonic) if needed, especially if training used resampling or class weights, which distort probabilities.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Derivation.** Let p = P(default | x), assumed well calibrated.

- Expected cost of **not flagging**: 19p (a missed default with probability p).
- Expected cost of **flagging**: 1·(1 − p) (a false alarm with probability 1 − p).

Flag when flagging is cheaper:

$$1-p < 19p \iff p > \frac{1}{1+19} = 0.05$$

At exactly p = 0.05 both actions cost 0.95, so the tie-break is arbitrary. The code below flags ties.

```python
C_FN = 19  # cost of a missed default
C_FP = 1   # cost of a false alarm

threshold = C_FP / (C_FP + C_FN)

probs = [0.02, 0.06, 0.8]
decisions = [int(p >= threshold) for p in probs]

print(threshold)  # 0.05
print(decisions)  # [0, 1, 1]
```

**Decisions** (1 = flag as default):

| p | Decision | Expected cost |
|---|---|---|
| 0.02 | Don't flag | 0.38 |
| 0.06 | Flag | 0.94 |
| 0.80 | Flag | 0.20 |

If the classifier's probabilities are not calibrated (for example, after class reweighting or resampling), calibrate them on held-out data before applying this threshold.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
## Deriving the threshold

Let *p* be the predicted probability of default.

- **Flag as default:** the expected cost is (1 − p) · 1, because a false alarm occurs if there is no default.
- **Don't flag:** the expected cost is p · 19, because a miss occurs if there is a default.

Flag when flagging is cheaper:

p · 19 > (1 − p) · 1 ⟹ 20p > 1 ⟹ **p > 0.05**

In general, the threshold is C_FP / (C_FP + C_FN) = 1/(1 + 19) = **0.05**.

This assumes the probabilities are well calibrated. If they are not, calibrate them first, for example with Platt scaling or isotonic regression.

## Python

```python
import numpy as np

C_FN, C_FP = 19, 1                     # missed default, false alarm
threshold = C_FP / (C_FP + C_FN)       # 0.05

probs = np.array([0.02, 0.06, 0.8])
decisions = probs > threshold          # True = flag as default

for p, d in zip(probs, decisions):
    print(f"p={p:.2f} -> {'DEFAULT' if d else 'no default'}")
print("threshold =", threshold)
```

**Output:**
```
p=0.02 -> no default
p=0.06 -> DEFAULT
p=0.80 -> DEFAULT
threshold = 0.05
```

At exactly p = 0.05 the two expected costs are equal, so either decision is optimal.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Derivation**

Let p = P(default | x). Flag as default (action 1) or not (action 0).

- Expected cost of predicting "no default": p · 19 (a missed default occurs with probability p).
- Expected cost of predicting "default": (1 − p) · 1 (a false alarm occurs with probability 1 − p).

Predict default when 1·(1 − p) < 19·p, which gives 1 < 20p, so

**p* = 1/(1+19) = 0.05**

Flag as default if p > 0.05. At exactly p = 0.05 the costs are equal, so either choice is fine. This assumes the probabilities are well calibrated.

**Python**

```python
import numpy as np

c_fn, c_fp = 19, 1
threshold = c_fp / (c_fp + c_fn)   # 0.05

p = np.array([0.02, 0.06, 0.8])
decisions = (p > threshold).astype(int)

print(threshold)   # 0.05
print(decisions)   # [0 1 1]
```

**Result**

- 0.02 → 0 (no default flag; expected cost 0.38 vs 0.98 for flagging)
- 0.06 → 1 (flag; expected cost 0.94 vs 1.14 for not flagging)
- 0.80 → 1 (flag; expected cost 0.20 vs 15.2 for not flagging)
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Derivation**

Let p = P(default | x), assumed to be calibrated.

- Flag as default: expected cost = (1 − p) · 1
- Don't flag: expected cost = p · 19

Flag when flagging is no more costly:

1 − p ≤ 19p, so p ≥ 1/(1 + 19) = **0.05**

In general, the threshold is t = C_FP / (C_FP + C_FN). At p = t the two actions cost the same, so the tie rule is arbitrary; here ties are flagged.

```python
import numpy as np

C_FN, C_FP = 19, 1
threshold = C_FP / (C_FP + C_FN)

p = np.array([0.02, 0.06, 0.8])
flag = (p >= threshold).astype(int)

print(threshold)  # 0.05
print(flag)       # [0 1 1]
```

**Decisions**

| p | Cost if flagged | Cost if not flagged | Decision |
|---|---|---|---|
| 0.02 | 0.98 | 0.38 | Don't flag |
| 0.06 | 0.94 | 1.14 | Flag |
| 0.80 | 0.20 | 15.20 | Flag |

**Caveat:** the 0.05 threshold is optimal only if the probabilities are calibrated for the deployment population. Check this with a reliability curve on held-out data, particularly near 0.05, and recalibrate if needed (e.g. Platt scaling or isotonic regression). Resampling or class weighting during training typically distorts probabilities, so correct for that before applying the threshold.
~~~~~~

</details>

## M5

Our fraud model uses chargeback counts computed from the full history of each card. Random validation looks excellent, production does not. Design a repair and a backtest for labels that arrive 30 days late. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Point-in-time feature construction, matured labels, temporal validation.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Diagnosis:** Full-history counts include chargebacks from after the transaction being scored, possibly including its own label. Random splits hide this leak.

**Repair**
- Count only chargebacks with `reported_at < txn_ts`, not those whose original purchase came earlier.
- Use the time the data reached your system, if later than `reported_at`.
- Apply the same rule to every aggregate, and share feature code between training and serving.
- Add fast signals (velocity, declines, amount deviation), since chargeback counts lag by about 30 days.

```sql
SELECT t.txn_id, COUNT(c.txn_id) AS prior_cbs
FROM txns t
LEFT JOIN chargebacks c
  ON c.card_id = t.card_id
 AND c.reported_at < t.txn_ts
GROUP BY t.txn_id;
```

**Backtest**

For each deployment date T:

```python
D = pd.Timedelta(days=30)
H = pd.Timedelta(days=7)  # retrain cadence

for T in cutoffs:
    mature = df[df.txn_ts < T - D]
    train = mature[mature.txn_ts < T - D - H]
    valid = mature[mature.txn_ts >= T - D - H]
    test = df[(df.txn_ts >= T) & (df.txn_ts < T + H)]
    # require T + H + D <= data_end
```

- Tune and set thresholds on `valid`, never `test`.
- If 30 days is only typical, use a high delay percentile for D and build training labels as known at T.
- Report PR-AUC, recall at fixed review capacity, and net loss per fold, including new cards separately.

**Release gate:** Replay logged production transactions, require feature parity, then run in shadow mode until labels mature. Expect backtest scores to fall; that is the honest baseline.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 4</summary>

~~~~~~text
**Cause:** full-history chargeback counts include future information, possibly the current transaction's own label. Random splits hide this.

**Repair:** at scoring time, count only chargebacks that had **already arrived**, using arrival time rather than transaction date. Apply the same point-in-time rule to every aggregate and encoder, in training and production.

**Backtest:** simulate weekly retraining. At cutoff `T`, train on transactions at least 30 days old, using labels known at `T`. Score the following week with frozen preprocessing, model and threshold. Evaluate once that week has matured.

```python
import pandas as pd

D = pd.Timedelta(days=30)

def add_counts(df):
    ev = df.loc[df.fraud.eq(1), ["card_id", "label_at"]].dropna()
    ev = ev.sort_values("label_at")
    ev["cb_count"] = ev.groupby("card_id").cumcount() + 1
    out = pd.merge_asof(df.sort_values("ts"), ev,
        left_on="ts", right_on="label_at", by="card_id",
        allow_exact_matches=False, suffixes=("", "_past"))
    return out.drop(columns="label_at_past").fillna({"cb_count": 0})

def backtest(df, cutoffs, fit, evaluate, data_end):
    x = add_counts(df)
    for T in cutoffs:
        end = T + pd.Timedelta(days=7)
        if end + D > data_end:
            continue
        train = x[x.ts <= T-D].copy()
        train["y"] = train.fraud.eq(1) & (train.label_at <= T)
        test = x[(x.ts > T) & (x.ts <= end)]
        model = fit(train.drop(columns=["fraud", "label_at"]))
        score = model.predict_proba(test.drop(columns=["fraud", "label_at"]))[:, 1]
        yield T, evaluate(test.fraud, score)
```

Report PR-AUC, recall at review capacity, and fraud value captured. If some labels take over 30 days, extend the maturity window.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Diagnosis:** Two leaks. (1) The full-history counts include chargebacks filed *after* the scored transaction, so the feature encodes the label. (2) Random splits put future rows of the same card in training. Production sees neither.

**Repair:** Build point-in-time features. A chargeback counts only if its *report date* precedes the transaction time. Model the 30-day delay explicitly.

**Backtest:** Use a rolling-origin evaluation. At cutoff `T`, train only on transactions with `ts ≤ T − 30d`, since only those labels have matured. Features may use only chargebacks reported by `T`. Score `(T, T+Δ]`. Then roll `T` forward. Group by card or check for card overlap, and report metrics per window to expose drift.

```python
import pandas as pd

def pit_cb_count(tx, cb):
    # tx: card_id, ts ; cb: card_id, reported_ts
    cb = cb.sort_values("reported_ts").assign(one=1)
    cb["cum"] = cb.groupby("card_id")["one"].cumsum()
    tx = tx.sort_values("ts")
    out = pd.merge_asof(tx, cb[["card_id","reported_ts","cum"]],
                        left_on="ts", right_on="reported_ts",
                        by="card_id", allow_exact_matches=False)
    return out.assign(cb_count=out["cum"].fillna(0)).drop(columns=["cum","reported_ts"])

def backtest(df, cutoffs, horizon="7D", delay="30D", fit=None, score=None):
    res = []
    for T in cutoffs:
        T = pd.Timestamp(T)
        train = df[df.ts <= T - pd.Timedelta(delay)]          # matured labels only
        test  = df[(df.ts > T) & (df.ts <= T + pd.Timedelta(horizon))]
        m = fit(train)
        res.append({"cutoff": T, **score(m, test)})
    return pd.DataFrame(res)
```

Labels in the test window must also be fully matured before scoring.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Diagnosis:** Two leaks. (1) Features use full-history chargeback counts, which include chargebacks that occur after the prediction time. (2) Random splits put the same card in train and test. In production, a chargeback is only known ~30 days after the transaction, so recent counts are systematically understated.

**Repair: point-in-time features.** For a transaction at time t, count only chargebacks *known* at t, i.e. those with `report_date <= t`. Use the date the chargeback was recorded, not the transaction date it refers to. Store event-time and knowledge-time separately, so history can be reconstructed as of any date.

**Labels:** a transaction at time t is labeled only once t + 30d has passed (optionally with a maturity buffer, e.g. 45d, for stragglers).

**Backtest:** rolling-origin, time-based.
- For each cutoff T: train on transactions with t ≤ T−30d, using labels known as of T and features as of each row's own time.
- Test on transactions in (T, T+Δ], with features as of their own times, and labels from the fully matured data.
- Add a gap of 30d between train and test, and group by card if cards recur heavily.
- Report metrics per fold (PR-AUC, recall at fixed review rate) and compare against the random-split number.

```python
def feat(tx, cb):  # cb has card, report_date
    m = tx.merge(cb, on="card")
    m = m[m.report_date < m.t]
    return (m.groupby(["card","t"]).size()
              .rename("cb_known").reset_index())

for T in cutoffs:
    tr = tx[tx.t <= T - pd.Timedelta("30D")]
    te = tx[(tx.t > T) & (tx.t <= T + pd.Timedelta("14D"))]
    # fit on tr, score te, record metrics
```
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Diagnosis:** Full-history counts include chargebacks that were unknown at scoring time, possibly including the transaction's own label. Random splits hide this and also mix future data into training.

**Repair**
- For a transaction at `t`, count only chargebacks on that card with `available_at < t`. Use the actual arrival timestamp, or `ts + 30d` if it's missing.
- Build training and serving features from the same logic, and log served values to check parity.
- Audit every other aggregate (merchant, device, target encodings) the same way.

**Backtest, for each retrain date T**
1. Train on transactions with `ts <= T - 30d`. Newer non-fraud labels are immature, not negative.
2. Tune and set thresholds on the latest slice of that mature data, with a 30-day gap before it.
3. Score `[T, T + horizon)`, with features updating as they would live.
4. Evaluate once all test labels mature, then roll forward.

Report PR-AUC, recall at fixed alert volume, and net loss per fold, split by new and known cards. If 30 days isn't a hard maximum, use a high percentile of observed delay. Blocked transactions lack true labels, so track them separately.

```python
import numpy as np
import pandas as pd

DELAY = pd.Timedelta(days=30)

def add_cb_count(df):
    # columns: card_id, ts, is_fraud; optional available_at
    df = df.reset_index(drop=True).copy()
    fallback = df["ts"] + DELAY
    df["available_at"] = (df["available_at"].fillna(fallback)
                          if "available_at" in df else fallback)
    out = np.zeros(len(df), dtype=int)
    for idx in df.groupby("card_id").indices.values():
        g = df.iloc[idx]
        known = np.sort(g.loc[g["is_fraud"] == 1, "available_at"].to_numpy())
        # side="left": strictly before t
        out[idx] = np.searchsorted(known, g["ts"].to_numpy(), side="left")
    df["cb_count"] = out
    return df

def folds(df, start, end, horizon=pd.Timedelta(days=30)):
    # end = data snapshot time
    T = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while T + horizon + DELAY <= end:
        train = df[df["ts"] <= T - DELAY]
        test = df[(df["ts"] >= T) & (df["ts"] < T + horizon)]
        yield T, train, test
        T += horizon
```
~~~~~~

</details>

## M6

Build an sklearn pipeline for a churn classifier with numeric age and categorical plan columns. Handle missing values and unseen plans. Show where to fit the transforms to avoid test leakage. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

ColumnTransformer plus imputation, unseen categories, fit on train.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Split first, then fit the whole pipeline on the training data only. The imputers, scaler, encoder and model then never learn from test rows.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# df: DataFrame with age, plan, and churn (0/1)
X, y = df[["age", "plan"]], df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler()),
])

categorical = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

model = Pipeline([
    ("prep", ColumnTransformer([
        ("num", numeric, ["age"]),
        ("cat", categorical, ["plan"]),
    ])),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# Transforms are refit inside each training fold
cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
print(f"CV AUC: {cv_auc.mean():.3f}")

# The only final fit: training data only
model.fit(X_train, y_train)

# Test data is only transformed, then scored
test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
print(f"Test AUC: {test_auc:.3f}")
```

- **Missing values:** age gets the training median plus a missingness flag if training ages had gaps. Missing plans become their own category.
- **Unseen plans:** these encode as all zeros instead of raising an error.
- **Leakage:** never call `fit` or `fit_transform` on `X` or `X_test`. Tune using cross-validation on `X_train`, and use the test set once.
- **Probabilities:** `class_weight="balanced"` distorts them, so remove it or calibrate if you need true churn rates.

If you're predicting future churn, prefer a time-based split. For repeated customers, use a grouped one.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Put all preprocessing inside the `Pipeline`, split first, and call `fit` only on the training data.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# df has columns: age, plan, churn (0/1)
X = df[["age", "plan"]]
y = df["churn"]

# 1. Split BEFORE fitting anything
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler()),
])
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer([
    ("num", numeric, ["age"]),
    ("cat", categorical, ["plan"]),
])
model = Pipeline([
    ("preprocess", preprocess),
    ("clf", LogisticRegression(max_iter=1000)),
])

# 2. CV refits the transforms within each training fold
cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
print(cv_auc.mean())

# 3. Fit on training data only
model.fit(X_train, y_train)

# 4. Test data is only transformed, never fitted
proba = model.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, proba))
print(classification_report(y_test, model.predict(X_test)))
```

- **Unseen plans** encode as all zeros instead of raising an error.
- **Missing values** should be `np.nan`. If `plan` contains `pd.NA`, convert it first: `df["plan"] = df["plan"].astype(object).where(df["plan"].notna(), np.nan)`.
- **Tuning:** pass the whole `model` to `GridSearchCV` using training data only.
- **Time-based churn:** split by date rather than randomly, and exclude features recorded after the prediction point.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
```python
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("churn.csv")          # columns: age, plan, churn
X, y = df[["age", "plan"]], df["churn"]

# 1. Split FIRST, before any fitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

categorical = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),  # unseen plans -> all zeros
])

preprocess = ColumnTransformer([
    ("num", numeric, ["age"]),
    ("cat", categorical, ["plan"]),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# 2. CV on training data only: transforms are refit inside each fold
print(cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc").mean())

# 3. Fit on train only, then transform/score test
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
```

**Leakage control:**
- The imputer medians, scaler mean/std, and encoder categories are learned only in `model.fit(X_train, ...)`. The test set is only ever passed through `transform`, via `score` or `predict`.
- Never call `fit` or `fit_transform` on the full `X` before splitting.
- Wrapping everything in one `Pipeline` makes `cross_val_score` and `GridSearchCV` refit the preprocessing per fold. This keeps validation folds clean.

**Missing values and unseen plans:**
- Missing `age` is filled with the training median.
- Missing `plan` becomes its own `"missing"` category.
- `handle_unknown="ignore"` encodes plans never seen in training as all zeros instead of raising an error.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# df has columns: age, plan, churn
X = df[["age", "plan"]]
y = df["churn"]

# 1. Split FIRST, before any fitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

categorical = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocess = ColumnTransformer([
    ("num", numeric, ["age"]),
    ("cat", categorical, ["plan"]),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# 2. Fit on training data only: imputer medians, scaler stats, and
#    plan categories are all learned from X_train
model.fit(X_train, y_train)

# 3. Test data only goes through transform/predict
print(classification_report(y_test, model.predict(X_test)))
```

**Key points**

- **Missing values:** Age gets the median, and plan gets a `"missing"` category. Both values are learned from training data only.
- **Unseen plans:** `handle_unknown="ignore"` encodes them as all zeros instead of raising an error.
- **Leakage:** `model.fit` runs only on `X_train`. The test set only calls `predict`, which applies the already-fitted transforms.
- **Cross-validation/tuning:** Pass `model` to `cross_val_score` or `GridSearchCV`. The whole pipeline is refit within each fold, so validation folds stay clean.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Split first, then call `fit` only on the training data. Because the preprocessing lives inside the pipeline, imputation medians, scaling statistics, and plan categories are learned from training rows only.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# df: DataFrame with age, plan, and binary churn (0/1)
X, y = df[["age", "plan"]], df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler()),
])

categorical = Pipeline([
    ("encode", OneHotEncoder(handle_unknown="ignore")),
])

model = Pipeline([
    ("prep", ColumnTransformer([
        ("num", numeric, ["age"]),
        ("cat", categorical, ["plan"]),
    ])),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

# Transforms are refit on the training portion of each fold
cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
print(f"CV AUC: {cv_auc.mean():.3f}")

# The only final fit: training data only
model.fit(X_train, y_train)

# Test data is only transformed, then scored
test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
print(f"Test AUC: {test_auc:.3f}")
```

- **Missing age:** filled with the training median, plus a missingness flag if training ages contain gaps.
- **Missing plan:** `OneHotEncoder` treats missing values as their own category when seen in training.
- **Unseen plan:** encoded as all zeros instead of raising an error.
- **Leakage:** never call `fit` or `fit_transform` on `X` or `X_test`. Tune using cross-validation on `X_train`, and use the test set once.

`class_weight="balanced"` helps with rare churners but distorts probabilities; remove it if you need calibrated scores. If customers repeat or data is time-ordered, use a group or time-based split instead.
~~~~~~

</details>

## M7

We train a recommendation model with implicit clicks. Users have repeated sessions. Design an offline test for recommending new products to returning users. Explain how to avoid leakage and popularity bias in evaluation. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Time split, known users, exclude seen, realistic candidates and bias check.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Split.** Use a global time cutoff, not random or leave-one-out splits: train on sessions before T1, validate on T1-T2, test after T2. Keep whole sessions on one side, with a gap if sessions straddle a cutoff.

**Cases.** Include users with history before T2. Predict at each test session's start, using only earlier events. Targets are clicked products the user never interacted with before. Report products launched after T2 separately, since ID-only models cannot score them.

**Leakage controls**
- Compute features, popularity counts, embeddings and normalisation as of prediction time.
- Restrict candidates to items live and in stock then.
- Tune on validation only; run the test once.

**Popularity bias**
- Rank the full eligible catalogue, not sampled negatives.
- Compare against recent-popularity and item-kNN baselines.
- Report Recall@K and NDCG@K by popularity bucket, plus coverage.
- If impressions and propensities are logged, add clipped, self-normalised IPS. Without them, popularity weighting is only a heuristic.

**Uncertainty.** Average per user, then bootstrap over users. Repeat across several cutoffs.

**Limitation.** Unclicked does not mean disliked, and logs reflect the old recommender's exposure. Confirm winners with an A/B test.

```python
seen = set(hist[hist.ts < session_start].item_id)
candidates = live_items(session_start) - seen
targets = set(session_clicks) & candidates  # skip if empty
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Assumption:** "new" means unseen by that user. Report launch cold-start items (no training clicks) as a separate slice.

**Split**
- Use global time cutoffs: train < T1, validation T1–T2, test T2–T3. No random or per-user leave-one-out splits.
- Cohort: users with pre-T2 history and a session in the test window.
- For each user's first test session, predict clicks on unseen items. Freeze history at session start.
- After tuning, refit on data before T2.

**Leakage**
- Build features, embeddings, vocabularies, popularity counts and negative samples only from data available at prediction time.
- Use point-in-time catalog, price and stock snapshots.
- Keep sessions crossing a cutoff out of training and testing.

**Popularity bias**
- Rank the full eligible catalog, not sampled negatives.
- Compare against recent-popularity and co-visitation baselines.
- Report Recall@K and NDCG@K overall and by head/mid/tail items (defined from training data), plus catalog coverage.
- Add inverse-propensity weighting only with credible exposure propensities; click frequency isn't exposure. Clip weights.
- Bootstrap confidence intervals by user.

Offline clicks reflect the old recommender's exposure, so confirm with an A/B test.

```python
seen = set(history.item_id)          # before session start
cands = eligible(session.start) - seen
target = set(session.clicks) - seen
if target:
    top = model.rank(history, cands)[:K]
    recall = len(target & set(top)) / len(target)
```
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 2</summary>

~~~~~~text
**Design**

1. **Temporal split.** Pick cutoff *T*. Train on clicks before *T*. Test on clicks in *[T, T+Δ]*.
2. **Population.** Keep only *returning users*, meaning users with at least one session before *T*.
3. **Targets.** Count only clicks on *new products*, meaning items first available at or after *T* (zero training interactions).
4. **Ranking task.** For each test user, rank all new items available at their session time. Report Recall@K and NDCG@K, averaged per user, not per click.

**Avoiding leakage**
- Compute all features, embeddings, item statistics and vocabularies from data before *T* only. Use item metadata as it existed at launch.
- Split by time, never randomly by click or session. A user's future sessions must not inform training.
- Tune hyperparameters on an earlier window (*T−Δ* to *T*), not on the test window.
- Drop test clicks driven by the old recommender, or log them for propensity correction.

**Avoiding popularity bias**
- Rank all new items rather than sampling negatives. If you must sample, match negatives on popularity.
- Compare against a "most-clicked new items" baseline.
- Stratify metrics by item popularity bucket and report catalog coverage.
- Optionally weight each click by 1/propensity, where propensity is the item's exposure probability.

```python
train = clicks[clicks.ts < T]
test  = clicks[(clicks.ts >= T) & (clicks.ts < T + D)]
new_items = set(items[items.launch_ts >= T].id)
returning = set(train.user)
test = test[test.user.isin(returning) & test.item.isin(new_items)]
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Goal:** measure whether the model surfaces products a returning user will click that are *new to them* and not merely popular.

**Split (temporal, per-user-aware)**
- Choose a global cutoff time T. Train on events before T; validate on a window after T; test on a later window. Never split randomly by event or session.
- Keep only test users with history before T (returning). Targets are first-time user-item clicks in the test window (item not in the user's training history).
- Fit all components (item embeddings, popularity counts, normalizers, negative samplers, hyperparameters) on train only. Exclude items first appearing after T, or report them separately as cold-start.
- Build features as of each request time; no aggregates that include future clicks. Don't let a session straddle the cutoff.

**Candidates and metrics**
- Rank all items (or a large sample), filtering out items the user already clicked.
- Report Recall@K, NDCG@K.
- Counter popularity bias: compare against a popularity baseline; report metrics by item-popularity bucket (head/torso/tail); add coverage, novelty, and sampled-negative evaluation with popularity-proportional sampling. Optionally use inverse-propensity weighting for clicks, since exposure is biased by the previous recommender.

**Validation**
- Bootstrap CIs over users.
- Follow with an online A/B test for causal impact.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Split.** Use a global time cutoff, not random or leave-one-out: train on clicks before T1, validate on T1–T2, test after T2. Keep sessions whole; drop or assign those crossing a boundary.

**Eligible users and items.** Returning users have at least one session before T2. Positives are test clicks on products the user never clicked before. Report separately products new to the catalogue (launched after T2), which need content features.

**Leakage controls**
- Compute popularity, embeddings, normalisation and features only from data available at prediction time.
- Tune on validation only; run test once.
- Candidates: all products in stock at the session's start, minus those the user has already clicked.
- Predict from the session start, or strictly from earlier clicks.

**Popularity bias**
- Rank the full catalogue; sampled negatives distort metrics.
- Include a recent-popularity baseline.
- Report Recall@K and NDCG@K by head/mid/tail, plus coverage.
- Add inverse-propensity-weighted metrics, clipped, using logged exposure probabilities. Item popularity is only a rough proxy.

**Statistics.** Average per user, then bootstrap over users, since sessions are correlated.

**Limit.** Unclicked doesn't mean disliked: users may never have seen the item. Log impressions, include some randomised exposure, and confirm winners with an A/B test.
~~~~~~

</details>

## M8

A regression model predicts weekly revenue by store. Show Python to bootstrap a 95% interval for MAE when errors within a store are correlated. Explain the sampling unit and one assumption. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Sample entire stores with replacement, preserve multiplicity, state estimand and assumption.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Use a **cluster bootstrap**: resample whole stores, not individual store-weeks.

```python
import numpy as np
import pandas as pd

def cluster_bootstrap_mae(df, n_boot=5000, seed=0):
    """df: held-out predictions with columns store, y_true, y_pred"""
    abs_err = (df["y_true"] - df["y_pred"]).abs()
    g = abs_err.groupby(df["store"]).agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()

    rng = np.random.default_rng(seed)
    n = len(g)
    idx = rng.integers(0, n, size=(n_boot, n))  # stores, with replacement
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return abs_err.mean(), lo, hi

mae, lo, hi = cluster_bootstrap_mae(test_df)
print(f"MAE {mae:.2f}, 95% CI [{lo:.2f}, {hi:.2f}]")
```

**Sampling unit:** the store. Each draw takes a store with all its weeks, preserving within-store correlation. Resampling rows would treat correlated weeks as independent, typically making the interval too narrow.

**Key assumption:** stores are independent draws from the target population. Shared shocks, such as holidays or regional promotions, violate this and can make the interval too narrow.

**Notes:**
- This MAE weights every store-week equally, so stores with more weeks count more. For equal store weighting, average the per-store MAEs instead.
- With few stores (roughly under 30), percentile intervals can undercover.
- The model is held fixed, so the interval excludes retraining variability.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Resample **whole stores**, not individual rows. This cluster bootstrap keeps each store's weekly errors together, preserving their within-store correlation.

```python
import numpy as np
import pandas as pd

def cluster_bootstrap_mae(df, n_boot=10_000, alpha=0.05, seed=42):
    """df needs columns: store, y_true, y_pred (held-out predictions)."""
    abs_err = (df["y_true"] - df["y_pred"]).abs()

    # Per-store sum and count make resampling fast
    g = abs_err.groupby(df["store"]).agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    n_stores = len(g)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_stores, size=(n_boot, n_stores))

    # Row-weighted MAE for each replicate
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)

    mae = sums.sum() / counts.sum()
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return mae, (lo, hi)

mae, ci = cluster_bootstrap_mae(df)
print(f"MAE: {mae:,.2f}; 95% CI: [{ci[0]:,.2f}, {ci[1]:,.2f}]")
```

**Sampling unit:** the store. Each replicate draws as many stores as observed, with replacement, including all weeks for each draw.

**Key assumption:** stores are independent and representative draws from the target store population. Shared shocks such as holidays or regional events can violate independence.

The interval is conditional on the fitted model, so it excludes training uncertainty. It may be unreliable with few stores. To weight stores equally, average the per-store MAEs instead.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 3</summary>

~~~~~~text
Because errors within a store are correlated, resample **whole stores**, not individual weeks (a cluster bootstrap).

```python
import numpy as np
import pandas as pd

def cluster_bootstrap_mae(df, store_col="store", y_col="y", pred_col="y_hat",
                          n_boot=5000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    abs_err = (df[y_col] - df[pred_col]).abs()

    # Per-store sum of absolute errors and row counts
    g = abs_err.groupby(df[store_col]).agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    n_stores = len(g)

    point = sums.sum() / counts.sum()

    # Resample stores with replacement
    idx = rng.integers(0, n_stores, size=(n_boot, n_stores))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)

    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return point, (lo, hi)

# mae, ci = cluster_bootstrap_mae(test_df)
```

**Sampling unit:** The store is the sampling unit. Each draw picks stores with replacement and keeps all of a selected store's weeks. This preserves the within-store correlation, so the interval isn't falsely narrow. Resampling individual rows would treat correlated weeks as independent and understate the uncertainty.

**Key assumption:** Stores are independent of one another and representative draws from the population you care about. The approach also needs enough stores (roughly 30 or more) for the percentile interval to be reliable. If errors are correlated *across* stores, for example through shared regional shocks, resample at that higher level, such as region.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Because errors within a store are correlated, resample whole stores (clusters), not individual store-weeks. This is a cluster bootstrap.

```python
import numpy as np
import pandas as pd

def cluster_bootstrap_mae(df, store_col="store", y_col="y", pred_col="pred",
                          n_boot=5000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    df = df.assign(abs_err=(df[y_col] - df[pred_col]).abs())
    g = df.groupby(store_col)["abs_err"].agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    n = len(g)

    maes = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)          # sample stores with replacement
        maes[b] = sums[idx].sum() / counts[idx].sum()

    lo, hi = np.percentile(maes, [100*alpha/2, 100*(1-alpha/2)])
    return df["abs_err"].mean(), (lo, hi)

# mae, (lo, hi) = cluster_bootstrap_mae(df)
```

**Sampling unit:** the store. Each draw selects stores with replacement and keeps all of each selected store's weeks, preserving within-store dependence. The MAE is recomputed as total absolute error divided by total weeks, so stores with more weeks get proportionally more weight, matching the pooled MAE.

**Key assumption:** stores are independent of one another (no shared shocks such as regional events or chain-wide promotions that correlate errors across stores), and the stores are a representative sample of the stores you want to generalize to. If there are common time shocks, consider a two-way or block bootstrap. Also, with few stores (e.g., under ~30), the percentile interval may be too narrow.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Use a **cluster bootstrap**: resample whole stores with replacement, keeping all of each selected store's weekly errors together.

```python
import numpy as np
import pandas as pd

def cluster_bootstrap_mae(df, n_boot=5000, seed=42):
    # df columns: store, y_true, y_pred (held-out data)
    errors = (df["y_true"] - df["y_pred"]).abs()
    stats = errors.groupby(df["store"]).agg(["sum", "count"])

    sums = stats["sum"].to_numpy()
    counts = stats["count"].to_numpy()
    n_stores = len(stats)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_stores, size=(n_boot, n_stores))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)

    low, high = np.percentile(boot, [2.5, 97.5])
    return errors.mean(), low, high

mae, low, high = cluster_bootstrap_mae(df)
print(f"MAE: {mae:.2f}, 95% CI: [{low:.2f}, {high:.2f}]")
```

**Sampling unit:** the store, not the store-week. Resampling individual weeks would treat correlated errors as independent, typically making the interval too narrow. Drawing entire stores preserves their within-store correlation.

**Key assumption:** stores are independent and representative of the target store population. Shared shocks, such as holidays or regional events, can violate this by correlating errors across stores.

**Notes:**
- This MAE weights each store-week equally, so stores with more weeks count more. For equal store weighting, bootstrap the per-store MAEs instead.
- With few stores (roughly under 30), percentile intervals may be unreliable.
- The interval evaluates a fixed model; it excludes retraining uncertainty.
~~~~~~

</details>
