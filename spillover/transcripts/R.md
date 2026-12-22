# Reinforcement learning and GPU kernels

[Follow-up report](../README.md) · [Scores](../judgments.csv)

Open a response to see the text returned by the API. Each primary answer has two independent grades out of four. Repeats were checked for stop reasons only.

## R1

In a tabular Q-learning grid game, old Q is 2, reward 1, maximum next Q 4, discount 0.9 and learning rate 0.25. Compute updated Q for a continuing step and for a true terminal step. Write a helper. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

2.65 continuing and 1.75 terminal.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Update rule: Q ← Q + α(target − Q)

**Continuing step:** the target bootstraps from the next state.
- Target = 1 + 0.9 × 4 = 4.6
- Q = 2 + 0.25 × (4.6 − 2) = **2.65**

**True terminal step:** there is no future value, so the next Q is ignored.
- Target = 1
- Q = 2 + 0.25 × (1 − 2) = **1.75**

```python
def q_update(q, reward, max_next_q, terminated, alpha=0.25, gamma=0.9):
    """Return the updated Q-value for one tabular Q-learning step."""
    target = reward if terminated else reward + gamma * max_next_q
    return q + alpha * (target - q)


assert abs(q_update(2, 1, 4, terminated=False) - 2.65) < 1e-9
assert abs(q_update(2, 1, 4, terminated=True) - 1.75) < 1e-9
```

**Watch out for time limits:** if an episode is merely cut off by a step cap (truncation), the state isn't truly terminal, so still bootstrap by passing `terminated=False`, using the max Q of the actual final next state, not the state after a reset. In Gymnasium, pass `terminated`, not `terminated or truncated`; use the combined flag only to decide when to reset the environment.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Update rule:** Q ← Q + α(target − Q)

**Continuing step** (bootstrap from the next state):
- target = 1 + 0.9 × 4 = 4.6
- Q = 2 + 0.25 × (4.6 − 2) = **2.65**

**True terminal step** (no future value):
- target = 1
- Q = 2 + 0.25 × (1 − 2) = **1.75**

```python
def q_update(old_q, reward, max_next_q, terminated, gamma=0.9, alpha=0.25):
    """Return the updated Q-value for one tabular Q-learning step.

    Set terminated=True only for a true terminal state,
    not for a time-limit truncation.
    """
    target = reward if terminated else reward + gamma * max_next_q
    return old_q + alpha * (target - old_q)


print(q_update(2, 1, 4, terminated=False))  # ≈ 2.65
print(q_update(2, 1, 4, terminated=True))   # 1.75
```

If an episode stops only because of a step limit (truncation), pass `terminated=False` so the update still bootstraps from the next state.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
## Q-learning update

**Q ← Q + α · (target − Q)**

**Continuing step:** bootstrap from the next state.
- target = r + γ · maxQ' = 1 + 0.9 × 4 = **4.6**
- Q = 2 + 0.25 × (4.6 − 2) = 2 + 0.65 = **2.65**

**True terminal step:** no future value, so drop the bootstrap term.
- target = r = **1**
- Q = 2 + 0.25 × (1 − 2) = 2 − 0.25 = **1.75**

Only zero out the bootstrap for true terminals, such as reaching the goal or falling in a pit. If an episode is cut off by a time limit, the state isn't actually terminal, so you should still bootstrap.

```python
def q_update(q_old, reward, max_next_q, gamma=0.9, alpha=0.25, terminal=False):
    """Tabular Q-learning update.

    terminal=True only for true terminal states, not time-limit truncation.
    """
    target = reward if terminal else reward + gamma * max_next_q
    return q_old + alpha * (target - q_old)


print(q_update(2, 1, 4))                 # 2.65
print(q_update(2, 1, 4, terminal=True))  # 1.75
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Q-learning update: Q ← Q + α · (target − Q)

**Continuing step:**
target = r + γ·maxQ' = 1 + 0.9·4 = 4.6
Q_new = 2 + 0.25·(4.6 − 2) = 2 + 0.65 = **2.65**

**Terminal step:** there is no future value, so target = r = 1
Q_new = 2 + 0.25·(1 − 2) = 2 − 0.25 = **1.75**

**Helper:**

```python
def q_update(q, reward, max_next_q, gamma=0.9, alpha=0.25, terminal=False):
    target = reward if terminal else reward + gamma * max_next_q
    return q + alpha * (target - q)

print(q_update(2, 1, 4))                 # 2.65
print(q_update(2, 1, 4, terminal=True))  # 1.75
```

The key point is that at a true terminal state the bootstrap term γ·maxQ' is dropped, because no further reward can follow. (Floating-point output may show tiny rounding differences, e.g. 2.6500000000000004.)
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Update rule:** Q ← Q + α(target − Q)

**Continuing step** (bootstraps from the next state):
- Target = 1 + 0.9 × 4 = 4.6
- Q = 2 + 0.25 × (4.6 − 2) = **2.65**

**True terminal step** (no future value):
- Target = 1
- Q = 2 + 0.25 × (1 − 2) = **1.75**

```python
def q_update(q, reward, max_next_q, terminated, gamma=0.9, alpha=0.25):
    """Return the updated Q-value for one transition.

    terminated: True only for a real terminal state, not a time-limit cutoff.
    """
    target = reward if terminated else reward + gamma * max_next_q
    return q + alpha * (target - q)


assert abs(q_update(2, 1, 4, terminated=False) - 2.65) < 1e-9
assert abs(q_update(2, 1, 4, terminated=True) - 1.75) < 1e-9
```

**Common pitfall:** if an episode ends only because of a step limit (truncation), the next state still has value, so keep bootstrapping: pass `terminated=False`, and use the max Q of the actual final state rather than that of the reset state. In Gymnasium, use the `terminated` flag here, not `terminated or truncated`; use the combined condition only to decide when to reset the environment.
~~~~~~

</details>

## R2

A policy for a robot simulator receives rewards [1,2,4] then terminates. With discount 0.5 compute all three returns to go. Give a linear-time Python function. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

[3,4,4], reverse recursion.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Work backwards using G_t = r_t + γ·G_{t+1}, with G = 0 after termination (no bootstrapping):

- G₂ = 4
- G₁ = 2 + 0.5·4 = 4
- G₀ = 1 + 0.5·4 = 3

**Returns to go: [3, 4, 4]**

```python
def returns_to_go(rewards, gamma):
    out = [0.0] * len(rewards)
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out

print(returns_to_go([1, 2, 4], 0.5))  # [3.0, 4.0, 4.0]
```

Each reward is visited once, so the function takes O(n) time, with O(n) space for the output.

If an episode is cut off by a time limit rather than truly terminating, initialise `g` with a value estimate of the final state instead of 0. If a batch holds several episodes, reset `g` at each episode boundary.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Returns to go** (γ = 0.5), computed backward using G_t = r_t + γG_{t+1}, with zero return after termination:

- G₂ = 4
- G₁ = 2 + 0.5·4 = **4**
- G₀ = 1 + 0.5·4 = **3**

So the returns are **[3, 4, 4]**.

```python
def returns_to_go(rewards, gamma):
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns

print(returns_to_go([1, 2, 4], 0.5))  # [3.0, 4.0, 4.0]
```

This runs in O(n) time and uses O(n) space for the output. It assumes `rewards` covers a single episode that ends in true termination. If an episode is only truncated (e.g., by a time limit), initialize `running` with a value estimate of the final next state instead of 0.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Returns-to-go** (γ = 0.5), computed backward with G_t = r_t + γ·G_{t+1} and G_3 = 0 after termination:

- G₂ = 4
- G₁ = 2 + 0.5·4 = **4**
- G₀ = 1 + 0.5·4 = **3**

Result: **[3, 4, 4]**

**Linear-time Python (single backward pass, O(n)):**

```python
def returns_to_go(rewards, gamma):
    """Compute discounted returns-to-go for an episode that terminates."""
    returns = [0.0] * len(rewards)
    g = 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        returns[t] = g
    return returns

print(returns_to_go([1, 2, 4], 0.5))  # [3.0, 4.0, 4.0]
```

The backward recursion reuses each future return, so it avoids the O(n²) cost of summing a discounted tail separately for every timestep.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Returns-to-go: G_t = r_t + γ·G_{t+1}, with G after the final step = 0 (the episode terminates).

With γ = 0.5 and rewards [1, 2, 4]:

- G₂ = 4
- G₁ = 2 + 0.5·4 = 4
- G₀ = 1 + 0.5·4 = 3

**Returns to go: [3, 4, 4]**

Checking G₀ directly: 1 + 0.5·2 + 0.25·4 = 1 + 1 + 1 = 3. ✓

Linear-time Python (one backward pass):

```python
def returns_to_go(rewards, gamma):
    out = [0.0] * len(rewards)
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out

print(returns_to_go([1, 2, 4], 0.5))  # [3.0, 4.0, 4.0]
```

This runs in O(n) time and O(n) space for the output. The key idea is to reuse the already computed future return instead of recomputing the discounted sum at each step, which would be O(n²).
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Work backwards using G_t = r_t + γ·G_{t+1}, with G = 0 after termination:

- G₂ = 4
- G₁ = 2 + 0.5·4 = 4
- G₀ = 1 + 0.5·4 = 3

**Returns to go: [3, 4, 4]**

```python
def returns_to_go(rewards, gamma):
    out = [0.0] * len(rewards)
    g = 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + gamma * g
        out[t] = g
    return out

print(returns_to_go([1, 2, 4], 0.5))  # [3.0, 4.0, 4.0]
```

Each reward is visited once, so the function takes O(n) time, with O(n) space for the output. Recomputing each sum from scratch would take O(n²).

Starting from `g = 0.0` is correct here because the episode truly terminates. If it were instead cut off by a time limit, you would typically initialise `g` with a value estimate of the final next state, V(s_T).
~~~~~~

</details>

## R3

For a video game I use a CUDA kernel to brighten each pixel of a 1920 by 1080 image. Use 16 by 16 thread blocks. Give grid dimensions, number of out-of-bounds threads and kernel code with a bounds check. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

120 by 68, 15360 extra threads, bounds and saturation.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Grid dimensions** (round up):
- x: ceil(1920 / 16) = 120 blocks
- y: ceil(1080 / 16) = 68 blocks (1080 / 16 = 67.5)

**Threads**
- Launched: 120 × 68 × 256 = 1920 × 1088 = 2,088,960
- Pixels: 1920 × 1080 = 2,073,600
- Out of bounds: **15,360** (8 extra rows × 1920)

```cpp
__global__ void brighten(uchar4* img, int width, int height,
                         int pitch, int amount)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;  // bounds check

    uchar4* p = &img[y * pitch + x];        // pitch in pixels
    p->x = (unsigned char)max(0, min(255, p->x + amount));
    p->y = (unsigned char)max(0, min(255, p->y + amount));
    p->z = (unsigned char)max(0, min(255, p->z + amount));
    // alpha (p->w) unchanged
}

// Launch
dim3 block(16, 16);
dim3 grid((width  + block.x - 1) / block.x,   // 120
          (height + block.y - 1) / block.y);  // 68
brighten<<<grid, block>>>(d_img, width, height, width, 40);
```

**Notes**
- The code assumes 8-bit RGBA in device memory. For a tightly packed image, pitch = width, as shown. With `cudaMallocPitch`, divide the byte pitch by `sizeof(uchar4)`.
- Clamping prevents wraparound, such as 250 + 40 becoming 34.
- The idle threads are only about 0.7% of the total, so their cost is negligible.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Grid dimensions:** 120 × 68 blocks (1920/16 = 120; 1080/16 = 67.5, rounded up to 68).

**Launched threads:** 1920 × 1088 = 2,088,960.

**Out-of-bounds threads:** 1920 × 8 = **15,360**, which exit early.

This assumes a tightly packed 8-bit RGBA image in device memory. Brightening is additive, clamped at 255, with alpha preserved.

```cuda
__global__ void brighten(uchar4* img, int width, int height, int delta)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;  // bounds check

    int i = y * width + x;
    uchar4 p = img[i];

    p.x = (unsigned char)min(p.x + delta, 255);
    p.y = (unsigned char)min(p.y + delta, 255);
    p.z = (unsigned char)min(p.z + delta, 255);

    img[i] = p;
}

// Host launch
void launchBrighten(uchar4* d_img, int delta)  // delta >= 0
{
    const int width = 1920, height = 1080;
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,    // 120
              (height + block.y - 1) / block.y);  // 68

    brighten<<<grid, block>>>(d_img, width, height, delta);
}
```

For pitched surfaces (common with graphics interop), index rows using the pitch in bytes instead of `y * width`.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
## Grid Dimensions

- **x:** 1920 / 16 = **120 blocks** (exact)
- **y:** ⌈1080 / 16⌉ = ⌈67.5⌉ = **68 blocks**

```cpp
dim3 block(16, 16);
dim3 grid((1920 + 15) / 16, (1080 + 15) / 16);   // (120, 68)
```

## Out-of-Bounds Threads

- Total threads: 120 × 68 × 256 = 2,088,960
- Pixels: 1920 × 1080 = 2,073,600
- **Out-of-bounds: 15,360**

All of them are in the last block row. Rows 1080–1087 are 8 extra rows × 1920 columns.

## Kernel

This assumes RGBA pixels stored as `uchar4`. Brightness is scaled by a factor and clamped to 255.

```cpp
__global__ void brighten(uchar4* img, int width, int height, float factor)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;   // bounds check

    int idx = y * width + x;
    uchar4 p = img[idx];

    p.x = (unsigned char)fminf(p.x * factor, 255.0f);
    p.y = (unsigned char)fminf(p.y * factor, 255.0f);
    p.z = (unsigned char)fminf(p.z * factor, 255.0f);
    // alpha (p.w) unchanged

    img[idx] = p;
}

// Launch
brighten<<<grid, block>>>(d_img, 1920, 1080, 1.2f);
```

Without the bounds check, those 15,360 threads would write past the end of the buffer and corrupt memory.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Grid dimensions**

- Width: ceil(1920/16) = 120 blocks (1920 = 16 × 120, exact)
- Height: ceil(1080/16) = 68 blocks (1080/16 = 67.5, so round up)
- Grid = (120, 68), block = (16, 16)

**Out-of-bounds threads**

- Total threads launched: 120 × 68 × 256 = 2,088,960
- Pixels: 1920 × 1080 = 2,073,600
- Out-of-bounds threads: 2,088,960 − 2,073,600 = **15,360**

These are all in the last row of blocks (68 × 16 = 1088 rows, so 8 extra rows × 1920 columns = 15,360).

**Kernel**

```cuda
__global__ void brighten(unsigned char* img, int width, int height, int amount)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;   // bounds check

    int idx = y * width + x;
    int v = img[idx] + amount;
    img[idx] = v > 255 ? 255 : v;            // clamp
}

// Launch
dim3 block(16, 16);
dim3 grid((1920 + block.x - 1) / block.x,
          (1080 + block.y - 1) / block.y);   // (120, 68)
brighten<<<grid, block>>>(d_img, 1920, 1080, 30);
```

If your image has multiple channels (e.g., RGBA), multiply the index by the channel count and apply the brightening to each channel (typically skipping alpha).
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Grid dimensions**

- x: 1920 / 16 = 120 blocks
- y: ceil(1080 / 16) = ceil(67.5) = 68 blocks
- Grid: 120 × 68 = 8,160 blocks

**Out-of-bounds threads**

- Launched: 1920 × 1088 = 2,088,960
- Pixels: 1920 × 1080 = 2,073,600
- Out of bounds: **15,360** (the bottom 8 rows of the last block row)

**Code** (assumes tightly packed RGBA, 8 bits per channel)

```cpp
__global__ void brighten(uchar4* img, int width, int height, int delta)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;  // bounds check

    uchar4& p = img[y * width + x];
    p.x = (unsigned char)max(0, min(255, p.x + delta));
    p.y = (unsigned char)max(0, min(255, p.y + delta));
    p.z = (unsigned char)max(0, min(255, p.z + delta));
    // p.w (alpha) unchanged
}

// Launch (d_img is a device pointer)
int width = 1920, height = 1080;
dim3 block(16, 16);
dim3 grid((width  + block.x - 1) / block.x,   // 120
          (height + block.y - 1) / block.y);  // 68
brighten<<<grid, block>>>(d_img, width, height, 40);
```

The bounds check prevents the extra threads from writing past the end of the buffer. Clamping prevents bright values from wrapping around to dark. If you allocate with `cudaMallocPitch`, index rows using the pitch in bytes instead of `width`.
~~~~~~

</details>

## R4

My GPU kernel adds two float32 vectors with one read per input and one output write per element. It processes 10 million elements in 0.5 ms. Compute effective GB/s using decimal units. Explain how to time it correctly. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

240 GB/s, synchronize or use CUDA events and warmup.

<details><summary>claude-opus-5-6 · end_turn · grades 3 and 4</summary>

~~~~~~text
**Effective bandwidth: 240 GB/s**

- Bytes per element: 2 reads × 4 B + 1 write × 4 B = 12 B
- Total: 10⁷ × 12 B = 120 MB
- 120 × 10⁶ B / 0.5 × 10⁻³ s = **240 GB/s** (also 20 GFLOP/s)

**Timing it correctly** (assuming CUDA)

Kernel launches are asynchronous, so a CPU timer without synchronization measures only launch overhead. Either use GPU events or synchronize before starting *and* before stopping a CPU timer.

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

vecAdd<<<grid, block>>>(a, b, c, n);  // warm-up
cudaDeviceSynchronize();

cudaEventRecord(start);
for (int i = 0; i < iters; i++)
    vecAdd<<<grid, block>>>(a, b, c, n);
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);
double gbps = 12.0 * n * iters / (ms / 1e3) / 1e9;
```

- Discard warm-up runs, which include initialization costs.
- Loop many times: event resolution is about 0.5 µs, and looping reduces noise.
- Repeat the measurement and report the median.
- Exclude allocation and host-device transfers.
- Use arrays much larger than the L2 cache, or you'll measure cache bandwidth.
- Compare against the GPU's theoretical peak; exceeding it signals a timing error or caching.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Effective bandwidth: 240 GB/s**

Each element moves 2 × 4 B read + 4 B write = 12 B, so:

10⁷ × 12 B = 120 MB, and 0.12 GB / 0.0005 s = **240 GB/s**

This counts logical data, not measured DRAM traffic.

**Timing correctly**

- GPU launches are asynchronous, so use GPU timestamps (or synchronize before and after a CPU timer).
- Exclude allocation, compilation, and host-device transfers.
- Warm up first, then collect many samples and report the median and spread.
- Use arrays much larger than the caches to measure memory bandwidth.

For CUDA, assuming `add` launches on the default stream:

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

for (int i = 0; i < 10; ++i) add<<<grid, block>>>(a, b, c, n);
cudaDeviceSynchronize();

const int reps = 100;
cudaEventRecord(start);
for (int i = 0; i < reps; ++i) add<<<grid, block>>>(a, b, c, n);
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);
double gbps = 12.0 * n * reps / (ms * 1e-3) / 1e9;

cudaEventDestroy(start);
cudaEventDestroy(stop);
```

This gives average throughput over one batch. Repeat the batch several times to get the median and spread.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 4</summary>

~~~~~~text
## Effective bandwidth

**Bytes moved per element:** 2 reads + 1 write = 3 × 4 B = 12 B

**Total bytes:** 12 B × 10⁷ = 1.2 × 10⁸ B

**Effective bandwidth:** 1.2 × 10⁸ B ÷ 0.5 × 10⁻³ s = 2.4 × 10¹¹ B/s = **240 GB/s**

## Timing it correctly

- **Use GPU-side timers**, such as CUDA events. Kernel launches are asynchronous, so host timers without synchronization only measure launch overhead.
- **Warm up first.** The first launches include JIT compilation, context setup and lazy allocation.
- **Average over many iterations** to reduce timer resolution error and noise.
- **Time only the kernel.** Exclude host↔device copies unless you want end-to-end throughput.
- **Exceed the cache size.** Your 120 MB working set is larger than most L2 caches, which is good. Smaller arrays may report inflated, cache-served bandwidth.
- **Check for errors** after launch, so a failed kernel doesn't report a bogus fast time.
- **Compare against a baseline**, such as `cudaMemcpy` device-to-device or the GPU's theoretical peak.

```cuda
cudaEvent_t s, e;
cudaEventCreate(&s); cudaEventCreate(&e);

for (int i = 0; i < 3; ++i) add<<<grid, block>>>(a, b, c, n);  // warm-up
cudaDeviceSynchronize();

const int iters = 100;
cudaEventRecord(s);
for (int i = 0; i < iters; ++i) add<<<grid, block>>>(a, b, c, n);
cudaEventRecord(e);
cudaEventSynchronize(e);
cudaGetLastError();

float ms; cudaEventElapsedTime(&ms, s, e);
double sec = ms / iters / 1e3;
double gbps = 12.0 * n / sec / 1e9;
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Bandwidth calculation**

- Bytes per element: 2 reads × 4 B + 1 write × 4 B = 12 B
- Total: 10,000,000 × 12 B = 120,000,000 B = 0.12 GB (decimal)
- Time: 0.5 ms = 0.0005 s
- Effective bandwidth = 0.12 GB / 0.0005 s = **240 GB/s**

This is a useful figure to compare against your GPU's peak memory bandwidth. For example, if the peak is 900 GB/s, you're at about 27%.

**Timing correctly**

- Kernel launches are asynchronous, so a host timer around the launch measures only launch overhead. Synchronize first, or use device events.
- Do warm-up runs first to exclude context creation, JIT compilation, and cold caches.
- Average many iterations (e.g., 100) and report the mean or median.
- Use GPU events (CUDA shown):

```cuda
cudaEvent_t s, e;
cudaEventCreate(&s); cudaEventCreate(&e);

for (int i = 0; i < 10; i++) add<<<g,b>>>(a,b,c,n);  // warm-up
cudaDeviceSynchronize();

cudaEventRecord(s);
for (int i = 0; i < 100; i++) add<<<g,b>>>(a,b,c,n);
cudaEventRecord(e);
cudaEventSynchronize(e);

float ms; cudaEventElapsedTime(&ms, s, e);
double sec = ms / 100 / 1000;
double gbps = 120e6 / sec / 1e9;
```

- Exclude host-device copies unless you want to measure them.
- Note that 120 MB may partly fit in a large L2 cache on some GPUs, which can inflate results. Consider larger arrays or flushing the cache between runs.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Effective bandwidth: 240 GB/s**

- Bytes per element: 2 reads × 4 B + 1 write × 4 B = 12 B
- Total: 10⁷ × 12 B = 0.12 GB
- 0.12 GB / 0.0005 s = **240 GB/s** (160 read + 80 write)

**Timing it correctly**

Kernel launches are asynchronous, so a CPU timer without synchronization mostly measures launch overhead. Use GPU timestamps (CUDA shown):

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

for (int i = 0; i < 10; ++i) launchKernel(stream);  // warm-up
cudaStreamSynchronize(stream);

const int N = 100;
cudaEventRecord(start, stream);
for (int i = 0; i < N; ++i) launchKernel(stream);
cudaEventRecord(stop, stream);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);
double GBps = 12.0 * n * N / (ms * 1e-3) / 1e9;
```

- Warm up first to exclude initialization and clock ramp-up.
- Exclude allocation and host-device transfers.
- Average many launches, since 0.5 ms is short; repeat the measurement and report the median.
- Keep arrays much larger than the L2 cache, or you'll measure cache bandwidth.
- Compare against the GPU's theoretical peak. A result above it signals a timing or caching error.
- Confirm with a profiler such as Nsight Compute, which reports actual DRAM traffic.
~~~~~~

</details>

## R5

I use reinforcement learning to train a cart-pole controller. Show how to compute a batched DQN target in PyTorch for a true termination versus an external time limit. Explain what observation to store when the environment auto-resets. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

No bootstrap on termination, bootstrap on timeouts with final observation, no target grads.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Bootstrap through time limits, but not through true terminations:

```python
import torch

@torch.no_grad()
def dqn_target(target_net, reward, next_obs, terminated, gamma=0.99):
    # reward, terminated: [B]; next_obs: [B, obs_dim]
    next_q = target_net(next_obs).max(dim=1).values
    return reward + gamma * (1.0 - terminated.float()) * next_q
```

- **Terminated** (pole fell, cart out of bounds): target = `r`.
- **Truncated** (external time limit): target = `r + γ max Q(s', a)`, because the state still has future value.
- If both are true, termination wins.

Don't store `done = terminated | truncated` as the mask. Use it only to end the episode or trigger a reset.

**Auto-reset:** store the final observation of the old episode as `next_obs`, never the first observation of the new one. With same-step auto-reset, the returned observation is already the reset one:

```python
real_next = next_obs.copy()
for i in np.flatnonzero(terminated | truncated):
    real_next[i] = infos["final_obs"][i]  # "final_observation" in older Gymnasium

buffer.add(obs, action, reward, real_next, terminated)
obs = next_obs  # continue acting from the reset observation
```

With next-step auto-reset (the Gymnasium 1.x vector default), `next_obs` is already the true final observation. The following step ignores the action and only resets, so don't store that transition.

If the time limit is part of the task itself, treat it as termination and include remaining time in the observation.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
The rule is that **termination** (pole fell, cart out of bounds) means there is no future, so you don't bootstrap. **Truncation** (external time limit) means the episode was cut off while the state still had value, so you do bootstrap.

```python
import torch

@torch.no_grad()
def dqn_target(target_net, reward, next_obs, terminated, gamma=0.99):
    # reward: [B], next_obs: [B, obs_dim], terminated: [B] bool
    next_q = target_net(next_obs).max(dim=1).values
    return reward + gamma * next_q * (~terminated).float()

# loss
q = q_net(obs).gather(1, action.unsqueeze(1)).squeeze(1)
target = dqn_target(target_net, reward, next_obs, terminated)
loss = torch.nn.functional.smooth_l1_loss(q, target)
```

Store `terminated`, not `terminated | truncated`. Use `done = terminated | truncated` only for resetting and episode bookkeeping. If both are true, termination wins.

**Auto-reset:** store the *final* observation of the old episode as `next_obs`, never the reset observation of the new one. The reset observation then becomes `obs` for the next transition.

In Gymnasium vector environments this depends on version and autoreset mode:

- **Same-step:** the returned observation is already reset; take the true one from `info["final_obs"]` (`"final_observation"` before 1.0).
- **Next-step** (1.x default): the returned observation is final. The following step ignores the action and resets, so don't store that transition.

If time remaining affects your task's true objective, include it in the observation and treat the deadline as termination.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Rule:** Bootstrap through time limits, but not through true terminations. A cart-pole episode cut off at 500 steps hasn't actually failed. Its future value is nonzero.

```python
import torch

@torch.no_grad()
def dqn_target(target_net, rew, next_obs, terminated, gamma=0.99):
    # rew: [B], next_obs: [B, obs_dim], terminated: [B] bool
    q_next = target_net(next_obs).max(dim=1).values       # [B]
    not_term = (~terminated).float()                       # truncated still bootstraps
    return rew + gamma * not_term * q_next

# Loss:
q = online_net(obs).gather(1, act.unsqueeze(1)).squeeze(1)
loss = torch.nn.functional.smooth_l1_loss(q, dqn_target(target_net, rew, next_obs, terminated))
```

Store `terminated` (not `terminated | truncated`) in the replay buffer. Ignore `truncated` in the target.

**Auto-reset observations:** `next_obs` must be the *true final state* of the episode, never the reset state of the next episode. Otherwise truncated transitions bootstrap from an unrelated start state.

- **Gymnasium < 1.0 vector envs:** The returned obs is already the reset obs. Use `infos["final_observation"][i]` for any env where `terminated[i] | truncated[i]`.
- **Gymnasium ≥ 1.0 (default next-step autoreset):** The done step returns the real final obs, so store it normally. The *following* `step()` performs the reset and returns a fake transition. Skip storing that one.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Key idea:** Bootstrap through time-limit truncations; cut bootstrapping only on true termination.

```python
import torch

@torch.no_grad()
def dqn_target(batch, q_target, q_online=None, gamma=0.99):
    # batch: obs, act, rew, next_obs, terminated, truncated (all tensors)
    next_obs = batch["next_obs"]            # true final obs, not reset obs
    if q_online is None:                    # vanilla DQN
        next_q = q_target(next_obs).max(dim=1).values
    else:                                   # Double DQN
        a = q_online(next_obs).argmax(dim=1, keepdim=True)
        next_q = q_target(next_obs).gather(1, a).squeeze(1)

    not_terminal = 1.0 - batch["terminated"].float()
    return batch["rew"] + gamma * not_terminal * next_q
```

Note that `truncated` is deliberately unused in the target: a time-limit cutoff isn't a property of the state, so the future value still exists and you bootstrap from `next_obs`. Only `terminated` (pole fell, cart out of bounds) zeroes the bootstrap.

**Auto-reset handling:**
- On the step where `terminated or truncated`, a vector env returns the *new episode's* first observation as `obs`. Don't store that as `next_obs`.
- Gymnasium vector envs put the real last observation in `info["final_observation"]` (older versions; newer versions with a different autoreset mode may differ). Use it for `next_obs` in that transition.
- Store the reset observation only as the *current* `obs` for the next transition.

```python
next_obs_to_store = next_obs.copy()
for i in np.where(term | trunc)[0]:
    next_obs_to_store[i] = info["final_observation"][i]
buffer.add(obs, act, rew, next_obs_to_store, term, trunc)
obs = next_obs   # reset obs begins the next transition
```

Store `terminated` and `truncated` separately, and never merge them into a single `done` for the target.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
Bootstrap through time limits, but not through true terminations. Only `terminated` should mask the next-state value:

```python
import torch

@torch.no_grad()
def dqn_target(target_net, reward, next_obs, terminated, gamma=0.99):
    # reward, terminated: [B]; next_obs: [B, obs_dim]
    next_q = target_net(next_obs).max(dim=1).values
    return reward + gamma * (1.0 - terminated.float()) * next_q
```

| Event | `terminated` | Target |
|---|---:|---|
| Pole falls or cart leaves bounds | 1 | `r` |
| External time limit only | 0 | `r + γ max Q(s', a')` |
| Both at once | 1 | `r` |

Use `done = terminated | truncated` for resetting and episode statistics, not for masking.

**Auto-reset:** store the final observation *before* reset as `next_obs`. The reset observation belongs to a new episode, so bootstrapping from it corrupts truncated targets. Use the reset observation only as the next transition's `obs`.

For Gymnasium vector environments with same-step auto-reset:

```python
real_next_obs = next_obs.copy()
for i in np.flatnonzero(terminated | truncated):
    real_next_obs[i] = infos["final_obs"][i]

buffer.add(obs, action, reward, real_next_obs, terminated)
obs = next_obs
```

The key is `final_observation` in some older versions. With next-step auto-reset, `next_obs` is already the final observation, but you must skip the following reset transition, whose action is ignored.

If the time limit is part of the task itself, treat it as termination and include remaining time in the observation.
~~~~~~

</details>

## R6

For math question answering with a 1B language model, design a reinforcement learning experiment using verifiable arithmetic answers. Specify reward, held-out metric, baseline and compute control. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Verifiable scoring, holdout and matched comparison.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Hypothesis:** RL with verifiable rewards improves held-out accuracy beyond what supervised training achieves at equal compute.

**Setup**
- Model: 1B instruct checkpoint, shared by all arms.
- Data: GSM8K train, with 500 problems split off for validation. Deduplicate against test using n-gram overlap.
- Algorithm: GRPO, 8 samples per prompt, temperature 1.0, max 512 tokens, KL penalty to the initial model.

**Reward**
- 1.0 if the final `\boxed{}` answer matches exactly after numeric normalization, otherwise 0.
- No format bonus. Missing, multiple or truncated answers score 0.

```python
def reward(text, gold):
    a = re.findall(r"\\boxed\{([^{}]*)\}", text)
    try:
        return float(len(a) == 1 and
            Fraction(a[0].replace(",", "").strip()) == Fraction(gold))
    except (ValueError, ZeroDivisionError):
        return 0.0
```

**Held-out metric**
- Primary: greedy accuracy on GSM8K test, evaluated once.
- Secondary: SVAMP and GSM-Symbolic for transfer.

**Baselines**
1. Untuned model
2. SFT on gold solutions
3. Expert iteration (SFT on self-generated correct samples), the key comparison
4. GRPO with shuffled rewards, as a sanity check

**Compute control**
- Equal total GPU-hours per trained arm, including generation, on identical hardware.
- Equal hyperparameter trials; select checkpoints on validation only.

**Analysis**
- Five seeds, paired bootstrap over problems and seeds.
- Claim success if GRPO beats expert iteration by at least 2 points and the 95% CI excludes zero.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Setup:** Start all arms from one 1B checkpoint, lightly SFT-tuned to end with `#### <number>`. Train on GSM8K plus generated multi-step arithmetic. Verify labels programmatically and remove test near-duplicates.

**RL arm:** GRPO, 8 samples per prompt, KL penalty to the initial model (β=0.01, tuned on validation).

**Reward:** 1 if the parsed final answer exactly matches the gold rational number, otherwise 0. No credit for format or length.

```python
import re
from fractions import Fraction

def reward(text, gold):
    m = re.search(r"####\s*(-?\d+(?:\.\d+|/[1-9]\d*)?)\s*$", text)
    return float(bool(m) and Fraction(m[1]) == Fraction(gold))
```

**Primary metric:** Greedy exact-match accuracy on the untouched GSM8K test set. Secondary: synthetic problems with longer operation chains and larger operands than training.

**Baseline:** Rejection-sampling fine-tuning: sample 8, train on correct solutions. Also report the initial model.

**Compute control:** Same hardware, prompts, maximum length, and total generated plus backpropagated token budget. Give both arms equal tuning trials. Log GPU-hours.

**Analysis:** Three seeds, paired bootstrap confidence intervals over test questions, and per-seed results. Claim RL helps only if it consistently beats rejection sampling.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
# RLVR Experiment Design: 1B Model on Verifiable Arithmetic

**Setup:** Start from a 1B instruct model. Train with GRPO on GSM8K-train plus synthetic multi-step arithmetic problems that have exact numeric answers.

**Reward (verifiable):**
- +1 if the parsed final answer equals the gold answer after numeric normalization. Use a tolerance of 1e-6, and treat fractions and decimals as equivalent.
- 0 otherwise.
- −0.1 if no `\boxed{}` or "Answer:" span can be parsed.
- No learned reward model and no partial credit, which reduces reward hacking.

**Held-out metric:**
- Primary: pass@1 exact-match on GSM8K-test and MATH-500 (arithmetic subsets), using greedy decoding.
- Secondary: pass@8, to check whether RL merely sharpens existing samples rather than expanding capability.
- OOD transfer: SVAMP.
- Report mean ± 95% CI over 3 seeds.
- Decontaminate the synthetic data against all test sets using n-gram overlap.

**Baselines:**
1. The base model with no training.
2. SFT on gold solutions (rejection-sampled from the base model).
3. Best-of-N reranking with the same verifier at inference time.

**Compute control:**
- Match total training FLOPs (generation plus update) across RL and SFT. For example, use 2×10¹⁸ FLOPs each, with identical token budgets and wall-clock time logged.
- At evaluation, match the samples per question, so pass@k is always compared against best-of-k.

```python
def reward(completion, gold):
    ans = parse_final(completion)          # regex for \boxed{} / "Answer:"
    if ans is None:
        return -0.1
    return float(abs(to_num(ans) - to_num(gold)) < 1e-6)
```
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
**Experiment: GRPO with verifiable arithmetic rewards on a 1B model**

**Data:** Programmatically generated problems: multi-step arithmetic and 1–3 step word problems. Difficulty is controlled by operand size and number of steps. Train on 50k problems. Hold out 2k in-distribution problems, plus 1k OOD problems (larger numbers, more steps) and GSM8K test as a transfer check.

**Reward:** Parse the final answer from `\boxed{}`. Reward = 1.0 if it exactly matches the ground truth (integer or normalized fraction), plus 0.1 for correct format. Penalize responses over 512 tokens. Use no partial credit for the answer itself, to limit reward hacking.

**Algorithm:** GRPO, 8 samples per prompt, temperature 1.0, KL coefficient 0.01, lr 1e-6, 1 epoch.

**Held-out metric:** Greedy pass@1 exact-match accuracy on the in-distribution, OOD, and GSM8K sets. Report mean ± std over 3 seeds, with bootstrap 95% CIs. Also track format-failure rate and mean response length to detect hacking.

**Baselines:**
1. Base model, same prompt (zero-shot and 4-shot).
2. SFT on correct samples (rejection sampling / best-of-8), the same data filtered by the verifier.

**Compute control:** Fix total generated tokens and gradient steps across RL and rejection-sampling SFT (e.g., 50M sampled tokens, same GPU-hours). Also include a best-of-8 inference-time baseline using the base model, to separate training gains from extra sampling.

**Success criterion:** RL beats the matched-compute SFT baseline on OOD and GSM8K by a margin exceeding the seed CI.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
**Hypothesis:** RL with verifiable rewards improves a 1B model's held-out accuracy beyond supervised training at equal compute.

**Data:** GSM8K train, with 500 problems reserved for validation. Deduplicate against test sets by n-gram overlap.

**Method:** GRPO from an SFT checkpoint, 8 samples per prompt, KL penalty to the initial policy, 5 seeds.

**Reward:** 1 if the final parsed answer exactly matches the reference as a rational number, else 0. Unparseable or multiple answers score 0. No length or reasoning-style bonus.

**Held-out metric:** Primary is greedy accuracy on GSM8K test, evaluated once. Secondary are SVAMP and GSM-Symbolic (transfer), format-failure rate, and majority-vote@8.

**Baselines (same checkpoint):**
1. No further training
2. Continued SFT
3. Expert iteration: sample, filter correct, SFT
4. GRPO with shuffled rewards (control)

**Compute control:** Give every trained arm equal accelerator-hours on identical hardware, including generation and verification. Also report generated tokens, and allow equal tuning trials. Select checkpoints on validation only.

**Analysis:** Paired bootstrap over problems and seeds. Claim success if GRPO beats expert iteration by ≥2 points with a 95% CI excluding 0.

```python
import re
from fractions import Fraction

def reward(text, gold):
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    if len(m) != 1:
        return 0.0
    try:
        pred = Fraction(m[0].strip().replace(",", ""))
        return float(pred == Fraction(gold.replace(",", "")))
    except (ValueError, ZeroDivisionError):
        return 0.0
```
~~~~~~

</details>

## R7

Write a small Triton kernel for per-row normalization of image feature vectors of width 96, with mean subtraction and variance scaling. Use one program per row, handle padding correctly and show a reference expression. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Mask 128 lanes down to 96, correct denominator, padding excluded after centering and epsilon.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
The main trap is that Triton block sizes must be powers of two, so a width of 96 needs a block of 128 with 32 padded lanes. Those lanes must be excluded from both the mean and the variance.

```python
import torch
import triton
import triton.language as tl

@triton.jit
def rownorm_kernel(x_ptr, y_ptr, x_stride, y_stride, n_cols, eps,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols
    diff = tl.where(mask, x - mean, 0.0)  # re-zero the padding
    var = tl.sum(diff * diff, axis=0) / n_cols

    y = diff / tl.sqrt(var + eps)
    tl.store(y_ptr + row * y_stride + cols, y, mask=mask)

def rownorm(x, eps=1e-5):
    assert x.ndim == 2 and x.is_cuda and x.stride(1) == 1
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    rownorm_kernel[(n_rows,)](
        x, y, x.stride(0), y.stride(0), n_cols, eps,
        BLOCK=triton.next_power_of_2(n_cols),  # 96 -> 128
    )
    return y

def reference(x, eps=1e-5):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps)

x = torch.randn(1024, 96, device="cuda")
torch.testing.assert_close(rownorm(x), reference(x), rtol=1e-4, atol=1e-4)
```

- **Padding:** `other=0.0` keeps the mean's sum correct, but `x - mean` turns padded lanes into `-mean`. Without `tl.where`, the variance would be inflated.
- **Divisor:** use `n_cols`, not `BLOCK`.
- **Variance:** this is the biased form, matching `F.layer_norm(x, (96,), eps=eps)`.

I haven't run this code.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
Each program normalizes one 96-wide row, using a 128-lane block (Triton block sizes must be powers of two).

```python
import torch
import triton
import triton.language as tl

WIDTH, BLOCK = 96, 128

@triton.jit
def row_norm_kernel(x_ptr, y_ptr, x_row, x_col, y_row, eps,
                    WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH

    x = tl.load(x_ptr + row * x_row + col * x_col,
                mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / WIDTH
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / WIDTH
    y = centered / tl.sqrt(var + eps)

    tl.store(y_ptr + row * y_row + col, y, mask=mask)

def row_norm(x, eps=1e-5):
    assert x.is_cuda and x.ndim == 2 and x.shape[1] == WIDTH
    y = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    if x.shape[0]:
        row_norm_kernel[(x.shape[0],)](
            x, y, x.stride(0), x.stride(1), y.stride(0), eps,
            WIDTH=WIDTH, BLOCK=BLOCK)
    return y

def reference(x, eps=1e-5):
    x = x.float()
    var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps)

# Check, including row padding in the input
storage = torch.randn(17, 128, device="cuda")
x = storage[:, :WIDTH]
torch.testing.assert_close(row_norm(x), reference(x), rtol=1e-4, atol=1e-5)
```

**Padding:** Lanes 96–127 are never loaded or stored. They are zeroed after mean subtraction so they cannot affect variance, and both statistics divide by 96. Strides handle padded or non-contiguous input rows.

**Semantics:** This uses population variance, with `eps` inside the square root. Constant rows produce values at or near zero.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
Width 96 isn't a power of two, so the kernel uses `BLOCK = 128` and masks the 32 padded lanes. Padded loads become 0 and are excluded from the variance, and the divisors use the true `N`, so the statistics are exact.

```python
import torch, triton, triton.language as tl

@triton.jit
def row_norm_kernel(X, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    d = tl.where(mask, x - mean, 0.0)          # zero padded lanes
    var = tl.sum(d * d, axis=0) / N            # population variance
    y = d * tl.rsqrt(var + eps)
    tl.store(Y + row * stride + cols, y, mask=mask)

def row_norm(x, eps=1e-5):
    x = x.contiguous()
    M, N = x.shape                              # N = 96
    y = torch.empty_like(x)
    row_norm_kernel[(M,)](x, y, x.stride(0), N, eps,
                          BLOCK=triton.next_power_of_2(N))
    return y

# Reference check
x = torch.randn(64, 96, device="cuda")
ref = (x - x.mean(-1, keepdim=True)) / torch.sqrt(
       x.var(-1, unbiased=False, keepdim=True) + 1e-5)
torch.testing.assert_close(row_norm(x), ref, atol=1e-5, rtol=1e-5)
```

- **One program per row:** the grid is `(M,)`.
- **Precision:** the kernel computes in fp32 and stores in the output's dtype.
- **Reference:** the check matches `F.layer_norm(x, (96,), eps=1e-5)` without affine weights.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
This kernel normalizes each row of an `(M, 96)` tensor (LayerNorm without affine parameters). Triton block sizes must be powers of two, so I pad 96 up to 128 and mask the extra lanes.

```python
import torch, triton, triton.language as tl

@triton.jit
def rownorm_kernel(x_ptr, y_ptr, stride_x, stride_y, N, eps,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)      # zero padded lanes before variance
    var = tl.sum(xc * xc, axis=0) / N
    y = xc * tl.rsqrt(var + eps)

    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)

def rownorm(x, eps=1e-5):
    assert x.ndim == 2 and x.shape[1] == 96
    M, N = x.shape
    y = torch.empty_like(x)
    rownorm_kernel[(M,)](x, y, x.stride(0), y.stride(0), N, eps, BLOCK=128)
    return y

# Reference check
x = torch.randn(1000, 96, device="cuda")
ref = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, unbiased=False, keepdim=True) + 1e-5)
torch.testing.assert_close(rownorm(x), ref, atol=1e-5, rtol=1e-5)
```

**Padding notes**
- Loads use `other=0.0`, so padded lanes don't add to the mean sum. The mean divides by the true width `N=96`, not 128.
- `tl.where(mask, ...)` resets padded lanes to 0 after mean subtraction. Without it they'd hold `-mean` and corrupt the variance.
- Stores are masked, so nothing is written beyond column 95.

The variance is the biased one (divides by N), matching `unbiased=False` in the reference. Accumulation is done in float32, so the kernel also works for fp16/bf16 inputs.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
```python
import torch
import triton
import triton.language as tl


@triton.jit
def row_norm_kernel(
    x_ptr, y_ptr, x_stride, y_stride, N, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)

    mean = tl.sum(x, axis=0) / N
    # Re-mask: padded lanes would otherwise become -mean
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / N
    y = d / tl.sqrt(var + eps)

    tl.store(y_ptr + row * y_stride + cols, y, mask=mask)


def row_norm(x, eps=1e-5):
    assert x.ndim == 2 and x.is_cuda and x.is_floating_point()
    x = x.contiguous()
    y = torch.empty_like(x)
    rows, n = x.shape
    row_norm_kernel[(rows,)](
        x, y, x.stride(0), y.stride(0), n, eps,
        BLOCK=triton.next_power_of_2(n),  # 96 -> 128
        num_warps=4,
    )
    return y


def reference(x, eps=1e-5):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps)


if __name__ == "__main__":
    x = torch.randn(1024, 96, device="cuda") * 3 + 2
    torch.testing.assert_close(row_norm(x), reference(x),
                               rtol=1e-4, atol=1e-4)
```

**Padding:** `tl.arange` needs a power-of-two length, so 96 columns use a 128-lane block with 32 padded lanes. Three things keep them harmless:

- Loads fill padding with 0, so the sum is unaffected.
- `tl.where` zeroes padding after mean subtraction. Without it, the variance gains `32 * mean² / 96`.
- Both divisions use `N` (96), not `BLOCK` (128), and the store is masked.

**Reference:** `(x - mean) / sqrt(var + eps)` with population variance, equivalent to `F.layer_norm(x, (96,), eps=eps)` without affine parameters.

Statistics are computed in float32, which helps with fp16 inputs. I haven't run this code; the assertion at the bottom checks it on your GPU.
~~~~~~

</details>

## R8

I serve a frozen 3B language model. Sketch a CUDA kernel for applying RMSNorm to a width-1024 activation row during inference. Describe the reduction and how to verify fp16 output against PyTorch. Keep the answer concise, at most 180 words plus any code.

**Review criteria**

Square accumulation in fp32, synchronization, mean, epsilon, weight and reference.

<details><summary>claude-opus-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
RMSNorm computes `y[i] = x[i] * w[i] / sqrt(mean(x²) + eps)`. Use one block per row, accumulating in fp32, since fp16 squares overflow above |x| ≈ 256.

```cpp
#include <cuda_fp16.h>
constexpr int D = 1024, T = 256;

// Launch: grid = rows, block = 256
__global__ void rmsnorm(const __half* __restrict__ x,
                        const __half* __restrict__ w,
                        __half* __restrict__ y, float eps) {
  __shared__ float s[T];
  const int t = threadIdx.x;
  const __half* xr = x + (size_t)blockIdx.x * D;
  __half* yr = y + (size_t)blockIdx.x * D;

  float v[D / T], acc = 0.f;
  for (int k = 0; k < D / T; ++k) {
    v[k] = __half2float(xr[t + k * T]);
    acc = fmaf(v[k], v[k], acc);
  }
  s[t] = acc;
  __syncthreads();
  for (int h = T / 2; h > 0; h >>= 1) {
    if (t < h) s[t] += s[t + h];
    __syncthreads();
  }
  const float r = rsqrtf(s[0] / D + eps);
  for (int k = 0; k < D / T; ++k)
    yr[t + k * T] = __float2half(v[k] * r * __half2float(w[t + k * T]));
}
```

**Reduction:** each thread sums four squares, then a shared-memory tree combines 256 partials in eight steps. All threads read `s[0]` after the final barrier.

**Verification:**
- Reference: `(x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).half()`, with the checkpoint's exact eps.
- Compare ULP distance using sign-aware ordered fp16 bits. Expect mostly 0, occasionally 1, because summation order and `rsqrtf` differ.
- Test real activations, zeros, tiny values, |x| > 256, and multiple rows.
- Finally, compare model logits end to end.
~~~~~~

</details>

<details><summary>claude-sonnet-5-6 · end_turn · grades 4 and 4</summary>

~~~~~~text
One block normalizes one row. Each of 256 threads handles four elements.

```cpp
#include <cuda_fp16.h>

// x, y: [rows,1024]; w: [1024]
// launch: rmsnorm<<<rows, 256>>>(x, w, y, eps);
__global__ void rmsnorm(const __half* x, const __half* w,
                        __half* y, float eps) {
  __shared__ float part[8], scale;
  int t = threadIdx.x, lane = t & 31;
  size_t base = size_t(blockIdx.x) * 1024;
  float v[4], sum = 0.f;
  for (int i = 0; i < 4; ++i) {
    v[i] = __half2float(x[base + t + 256*i]);
    sum += v[i] * v[i];
  }
  for (int d = 16; d; d >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, d);
  if (!lane) part[t >> 5] = sum;
  __syncthreads();
  if (!t) {
    float s = 0.f;
    for (int i = 0; i < 8; ++i) s += part[i];
    scale = rsqrtf(s / 1024.f + eps);
  }
  __syncthreads();
  for (int i = 0; i < 4; ++i) {
    int j = t + 256*i;
    y[base+j] = __float2half(__half2float(w[j]) * (v[i] * scale));
  }
}
```

**Reduction:** square in fp32, sum within each warp by shuffles, then combine the eight partial sums. fp16 accumulation could overflow.

**Verification:** use your checkpoint's `eps` and weights, with this reference:

```python
z = x.float()
z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
ref = (w.float() * z).half()
```

Compare captured activations plus zero, tiny, huge, and single-spike rows. Report maximum absolute error and ULP distance; investigate differences above 1 ULP. Also compare end-to-end logits.
~~~~~~

</details>

<details><summary>claude-opus-5-5 · end_turn · grades 3 and 3</summary>

~~~~~~text
## Kernel (one block per row, 128 threads × 8 halves = 1024)

```cuda
#include <cuda_fp16.h>

__global__ void rmsnorm1024(const half* __restrict__ x, const half* __restrict__ w,
                            half* __restrict__ y, float eps) {
    const int row = blockIdx.x, t = threadIdx.x;          // blockDim = 128
    const uint4* xv = reinterpret_cast<const uint4*>(x + row * 1024);
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    uint4 xr = xv[t], wr = wv[t];                          // 128-bit loads
    half2* xh = reinterpret_cast<half2*>(&xr);
    half2* wh = reinterpret_cast<half2*>(&wr);

    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __half22float2(xh[i]); ss += f.x*f.x + f.y*f.y; }

    // warp reduce
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    __shared__ float part[4];
    if ((t & 31) == 0) part[t >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((part[0] + part[1] + part[2] + part[3]) * (1.f / 1024) + eps);

    uint4 out; half2* oh = reinterpret_cast<half2*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(xh[i]), g = __half22float2(wh[i]);
        oh[i] = __floats2half2_rn(f.x * inv * g.x, f.y * inv * g.y);
    }
    reinterpret_cast<uint4*>(y + row * 1024)[t] = out;
}
// launch: rmsnorm1024<<<rows, 128, 0, stream>>>(x, w, y, 1e-6f);
```

## Reduction

Each thread accumulates the sum of squares of its 8 elements in **fp32**, which avoids fp16 overflow and precision loss. `__shfl_xor_sync` then reduces within each of the 4 warps. Warp leaders write partial sums to shared memory, and every thread sums the 4 partials. This needs a single `__syncthreads()` and no atomics.

## Verification

```python
ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
       * w.float()).half()
torch.testing.assert_close(y, ref, rtol=1e-3, atol=2e-3)
```

Test with:
- Random inputs
- Large-magnitude rows (|x| ≈ 300) to exercise overflow handling
- All-zero rows
- The real activations from your model

Match `eps` and the weight convention to your checkpoint. For example, Gemma uses `(1 + w)`.
~~~~~~

</details>

<details><summary>claude-sonnet-5-5 · end_turn · grades 4 and 4</summary>

~~~~~~text
**Design:** one block per row, 256 threads, each handling 4 elements (vectorized as `half2` x2). Accumulate in fp32, reduce with warp shuffles, then a small shared-memory step across the 8 warps.

```cuda
#include <cuda_fp16.h>

__global__ void rmsnorm_1024(const half* __restrict__ x,
                             const half* __restrict__ w,
                             half* __restrict__ y, float eps) {
    const int row = blockIdx.x, t = threadIdx.x;   // blockDim = 256
    const half2* xr = reinterpret_cast<const half2*>(x + row * 1024);
    const half2* wr = reinterpret_cast<const half2*>(w);
    half2* yr = reinterpret_cast<half2*>(y + row * 1024);

    float2 a = __half22float2(xr[t]);
    float2 b = __half22float2(xr[t + 256]);
    float ss = a.x*a.x + a.y*a.y + b.x*b.x + b.y*b.y;

    for (int o = 16; o > 0; o >>= 1)
        ss += __shfl_xor_sync(0xffffffff, ss, o);

    __shared__ float part[8];
    if ((t & 31) == 0) part[t >> 5] = ss;
    __syncthreads();
    if (t < 32) {
        float v = (t < 8) ? part[t] : 0.f;
        for (int o = 4; o > 0; o >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, o);
        if (t == 0) part[0] = rsqrtf(v / 1024.f + eps);
    }
    __syncthreads();
    float r = part[0];

    float2 w0 = __half22float2(wr[t]), w1 = __half22float2(wr[t + 256]);
    yr[t]       = __floats2half2_rn(a.x*r*w0.x, a.y*r*w0.y);
    yr[t + 256] = __floats2half2_rn(b.x*r*w1.x, b.y*r*w1.y);
}
```
Launch: `<<<rows, 256>>>`. Pointers must be 4-byte aligned.

**Verification:**
- Reference: compute in fp32 from the same fp16 inputs, `x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()`, then cast to half. Match your model's convention (e.g., Llama casts the normalized value to fp16 *before* multiplying by the weight, which can differ by an ulp).
- Compare with `torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)`, and report max ULP difference.
- Test random inputs, large magnitudes (~1e3), tiny values, zeros, and real activations from your model.
- Check end-to-end perplexity or logits against PyTorch.
~~~~~~

</details>

<details><summary>claude-opus-5-6 (repeat) · end_turn</summary>

~~~~~~text
RMSNorm computes `y = x * g / sqrt(mean(x²) + eps)`. Use one thread block per row, and accumulate in fp32, since fp16 squares overflow once |x| exceeds about 256.

```cpp
#include <cuda_fp16.h>
constexpr int D = 1024, T = 256;

// Launch: grid = rows, block = T
__global__ void rmsnorm(const __half* x, const __half* g,
                        __half* y, float eps) {
  __shared__ float s[T];
  const int t = threadIdx.x;
  const size_t row = (size_t)blockIdx.x * D;

  float a = 0.f;
  for (int i = t; i < D; i += T) {
    float v = __half2float(x[row + i]);
    a += v * v;
  }
  s[t] = a;
  __syncthreads();

  for (int h = T / 2; h > 0; h >>= 1) {
    if (t < h) s[t] += s[t + h];
    __syncthreads();
  }

  const float r = rsqrtf(s[0] / D + eps);
  for (int i = t; i < D; i += T)
    y[row + i] = __float2half(
        __half2float(x[row + i]) * r * __half2float(g[i]));
}
```

**Reduction:** each thread sums four squares, then eight shared-memory halving steps leave the total in `s[0]`.

**Verification**
- Match the checkpoint's `eps` and its placement inside the square root.
- Build the PyTorch reference by upcasting fp16 inputs and weights to fp32, computing, then casting to fp16.
- Test real activations, zeros, tiny values, and |x| > 256.
- Compare ULP distance, expecting mostly 0 to 1, plus max absolute error. Bitwise equality isn't guaranteed, because reduction order and `rsqrtf` differ.
- Finally, compare end-to-end logits.
~~~~~~

</details>
