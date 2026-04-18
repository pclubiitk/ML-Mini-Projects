# GPT2 Architecture Scripting

## Key, Value, Query Initialization
```python
self.c_attn = nn.Linear(config.n_embed, 3 * config.n_embed)
```

Instead of three separate linear layers for Query, Key, and Value, all three are computed in a **single batched linear projection** for efficiency.

| Property | Value |
|---|---|
| Input Features | 768 (`n_embed`) |
| Output Features | 2304 (`3 × n_embed`) |
| Weight Matrix Shape | `(768, 2304)` |
| Bias Shape | `(2304,)` |
| Total Parameters | 768 × 2304 + 2304 = **1,771,776** |

The output will later be **split into 3 equal chunks** of size 768, one each for Q, K, and V.

### Output Projection — `self.c_proj`
```python
self.c_proj = nn.Linear(config.n_embed, config.n_embed)
```
After all heads compute their attention outputs and are concatenated back together, this linear layer **re-projects** the result back into the embedding space.

| Property | Value |
|---|---|
| Input Features | 768 |
| Output Features | 768 |
| Total Parameters | 768 × 768 + 768 = **590,592** |

---

### Causal Mask
```python
self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                    .view(1, 1, config.block_size, config.block_size))
```
This creates a **lower-triangular matrix** (a fixed, non-trainable tensor) that enforces causality.

- `register_buffer` stores it as part of the model state (it moves with `.to(device)`) but it is **not updated during backpropagation**.
- `torch.tril` zeroes out the upper triangle, leaving a mask like:

```
[[1, 0, 0, 0],
 [1, 1, 0, 0],
 [1, 1, 1, 0],
 [1, 1, 1, 1]]
```

- `.view(1, 1, T, T)` reshapes it for broadcasting across the `(Batch, Heads, T, T)` attention score tensor.
- Positions where the mask is `0` (upper triangle) get filled with `-inf` before softmax, making those attention weights effectively **zero** — the model cannot attend to future tokens.

---

## `forward`: The Attention Computation

### Input
```python
B, T, C = x.size()
```
| Symbol | Meaning | Example (GPT-2 Small) |
|---|---|---|
| `B` | Batch size | 8 |
| `T` | Sequence length (number of tokens) | up to 1024 |
| `C` | Embedding dimension | 768 |

---

### Step 1 — Compute Q, K, V
```python
qkv = self.c_attn(x)                          # (B, T, 3C)
q, k, v = qkv.split(self.n_embed, dim=2)      # each: (B, T, C)
```
The single linear layer produces a `(B, T, 2304)` tensor which is immediately split along the last dimension into three `(B, T, 768)` tensors: the Query, Key, and Value matrices.

---

### Step 2 — Reshape for Multi-Head Attention
```python
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, 12, T, 64)
q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, 12, T, 64)
v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, 12, T, 64)
```
Each `(B, T, 768)` matrix is **split across 12 heads**, giving each head its own 64-dimensional subspace to attend in.

- `.view(B, T, 12, 64)` — splits the 768-dim embedding into 12 × 64
- `.transpose(1, 2)` — swaps the `T` and `n_head` dimensions so heads are the leading batch dimension, making the subsequent matrix multiplications operate **per-head in parallel**

---

### Step 3 — Scaled Dot-Product Attention Scores
```python
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
```
This is the core attention formula: **softmax(QKᵀ / √dₖ) · V**

- `q @ k.transpose(-2, -1)` — matrix multiply `(B, 12, T, 64) × (B, 12, 64, T)` → `(B, 12, T, T)`
  - Each entry `[b, h, i, j]` measures how much token `i` should attend to token `j`, from the perspective of head `h`
- `* (1.0 / math.sqrt(64))` = `* 0.125` — **scaling** prevents dot products from growing too large in magnitude, which would push softmax into regions with near-zero gradients

---

### Step 4 — Apply the Causal Mask
```python
att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
att = F.softmax(att, dim=-1)
```
- `masked_fill` replaces all positions in the upper triangle (future tokens) with `-inf`
- After `softmax`, `-inf` becomes exactly `0.0` — those positions contribute **nothing** to the output
- `dim=-1` means softmax is applied across the last dimension (the "key" dimension), so each query token's attention weights sum to 1

The resulting `att` tensor has shape `(B, 12, T, T)` — a probability distribution over past tokens for each query position.

---

### Step 5 — Weighted Aggregation of Values
```python
y = att @ v    # (B, 12, T, T) @ (B, 12, T, 64) → (B, 12, T, 64)
```
Each token's output is the **weighted sum of all Value vectors**, where the weights come from the attention scores. High-attention tokens contribute more to the output representation.

---

### Step 6 — Reassemble Heads & Project
```python
y = y.transpose(1, 2).contiguous().view(B, T, C)   # (B, T, 768)
y = self.c_proj(y)                                  # (B, T, 768)
```
- `.transpose(1, 2)` — restores shape to `(B, T, 12, 64)`
- `.contiguous()` — ensures memory layout is contiguous after the transpose (required before `.view`)
- `.view(B, T, C)` — **concatenates** all 12 heads back into a single 768-dim vector per token
- `self.c_proj` — a final linear projection that lets the model learn how to best **mix information across heads**

---

## How It Connects to Surrounding Layers

**Input comes from:**
A residual stream — the sum of the token embedding and positional embedding (on the first block), or the output of the previous transformer block's LayerNorm.

**Output feeds into:**
The result `y` is **added back to the residual stream** (`x = x + attn(ln1(x))`), then passed through LayerNorm and the MLP (Feed-Forward) sub-layer of the same transformer block.

---

## Summary of Tensor Shapes (GPT-2 Small, B=8, T=512)

| Stage | Tensor | Shape |
|---|---|---|
| Input | `x` | `(8, 512, 768)` |
| After `c_attn` | `qkv` | `(8, 512, 2304)` |
| After split | `q, k, v` | `(8, 512, 768)` each |
| After reshape | `q, k, v` | `(8, 12, 512, 64)` each |
| Attention scores | `att` | `(8, 12, 512, 512)` |
| After `att @ v` | `y` | `(8, 12, 512, 64)` |
| After reassembly | `y` | `(8, 512, 768)` |
| After `c_proj` | `y` | `(8, 512, 768)` |