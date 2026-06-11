# ChessGNN Phase 2 — Deep Logic Analysis

> [!NOTE]
> All 10 bugs documented below have been fixed as of 2026-05-04.

> [!IMPORTANT]
> This document focuses exclusively on **logic-level** bugs — incorrect math, wrong tensor indexing, semantic mismatches, and silent failures. Surface-level issues (style, naming, dead code) are excluded.

---

## ✅ Bug 1: Transition NLL Missing `log(2π)` Constant — Distorted Gradient Ratio (FIXED)

**Files**: [training.py:L1676-L1688](file:///d:/app/chess/chessgnn/training.py#L1676-L1688), [world_model_vae.py:L679-L691](file:///d:/app/chess/chessgnn/world_model_vae.py#L679-L691)

The transition NLL is computed as:

```python
nll = 0.5 * (z_next_logvar[:, :T_eff] + (sq_err / variance).clamp(max=100.0))
```

The correct Gaussian NLL per dimension is:

$$\text{NLL} = \frac{1}{2}\left[\log\sigma^2 + \frac{(x-\mu)^2}{\sigma^2} + \log(2\pi)\right]$$

The `log(2π) ≈ 1.8379` constant is missing. While this doesn't affect the *gradient direction* (it's a constant), it **biases the loss scale relative to other losses** (KL, reconstruction). With `d_z = 256`, the missing constant contributes `0.5 * 256 * 1.8379 ≈ 235 nats` per sample. This means:

- The transition loss is **artificially lower** than its true NLL value
- The EMA loss normalization (`_loss_ema["transition"]`) tracks a deflated baseline
- The `phase2_transition_weight` needs to be set ~2-3× higher than it should be to compensate

**Impact**: The adaptive weight system (`_normalize_loss_component`) divides by a deflated EMA, making the transition loss appear relatively larger after normalization than intended. This is a **systematic calibration error**.

**Fix**: Add `+ math.log(2 * math.pi)` inside the NLL, or accept the missing constant by documenting it explicitly and adjusting default weights.

---

## 🔴 Bug 2: `model.dream()` Uses Wrong Indexing on Trajectory Tensor

**File**: [model.py:L862](file:///d:/app/chess/chessgnn/model.py#L862)

```python
if refine_with_diffusion:
    z_final = traj[-1]  # [B, d_z]  ← BUG
```

The `traj` tensor returned by `parallel_dream()` has shape `[n_steps+1, B, d_z]`, so `traj[-1]` correctly gets the last step `[B, d_z]`. **However**, `dream()` (sequential KV-cache) also returns `[n_steps+1, B, d_z]` via `torch.stack(trajectory, dim=0)`.

BUT — `values` at L848 is computed as:
```python
values = self.value_head_z(traj.reshape(-1, self.d_z)).view(traj.size(0), -1)
```

This reshapes `[n_steps+1, B, d_z]` → `[(n_steps+1)*B, d_z]` → values `[n_steps+1, B]`. The `.view(traj.size(0), -1)` treats dim-0 as time, dim-1 as batch. This is correct.

**However**, at L855-856:
```python
"mean_value": values.mean(dim=-1),   # [n_steps+1] ← averages over B (batch)
"std_value": values.std(dim=-1, unbiased=False),
```

This averages values **across the batch dimension**, not across time. The user expects `mean_value` to represent the average value *along the trajectory* for each batch element. But the result is `[n_steps+1]` — the average value across batch at each timestep.

**Impact**: `mean_value` and `std_value` have shape `[n_steps+1]` instead of `[B]`. Any downstream code using these for move selection (e.g., picking the trajectory with highest mean value) operates on the wrong axis.

**Fix**:
```python
"mean_value": values.mean(dim=0),  # [B] — average over time steps
"std_value": values.std(dim=0, unbiased=False),
```

---

## 🔴 Bug 3: `scaler.step()` Called Per-Optimizer Without Single `scaler.update()` Guard

**File**: [training.py:L1200](file:///d:/app/chess/chessgnn/training.py#L1200), [L1870](file:///d:/app/chess/chessgnn/training.py#L1870)

Inside `_step_unscaled_optimizers`:
```python
self.scaler.step(opt)         # L1200 — called for EACH optimizer
opt.zero_grad(set_to_none=True)
```

Then at L1870:
```python
self.scaler.update()  # called ONCE after all optimizers step
```

The `GradScaler.step(optimizer)` skips the step internally if it detects inf/nan in the unscaled grads. But the scaler tracks a **single global scale factor** across all optimizers. When one optimizer is skipped due to non-finite grads (L1156-1188), the others still step, but the scaler's `_found_inf_per_device` may be set to True by the skipped optimizer's gradients.

**The real issue**: `scaler.step()` is designed to be called with **one optimizer at a time**, and each call checks the `_found_inf_per_device` flag. But the code calls `scaler.unscale_(opt)` in a loop first (L1860-1861), which sets `_found_inf_per_device` for **all** optimizers together. If *any* optimizer has inf grads, `_found_inf_per_device` is set to True, and **all** subsequent `scaler.step()` calls will skip.

However, the code handles this by **manually checking for finite grads per-optimizer** (L1142-1148) and zeroing bad grads before calling `scaler.step()`. This means `scaler.step()` should always see clean grads when called.

**But there's a subtle issue**: after `scaler.unscale_(opt)` is called on all optimizers (L1860-1861), the `_found_inf_per_device` is already set. Even if the code manually zeros bad grads, `scaler.step()` checks the *already-set* flag rather than re-scanning the gradients. This means:

- If optimizer A has inf grads → `scaler.unscale_(A)` sets `_found_inf_per_device = True`
- Code zeros A's grads and skips A
- `scaler.step(B)` is called, but scaler already has `_found_inf = True` → **B is also skipped**

**Impact**: A single optimizer with bad gradients causes **all** optimizers to skip their step, even if their own gradients are perfectly finite. This silently stalls training.

**Fix**: Call `scaler.unscale_()` individually per optimizer, check grads, and call `scaler.step()` before moving to the next optimizer. Or reset `_found_inf_per_device` between optimizer steps.

---

## 🔴 Bug 4: `TransformerTransitionModel.forward()` — Residual Connection Creates Self-Referencing Target

**File**: [world_model_vae.py:L282](file:///d:/app/chess/chessgnn/world_model_vae.py#L282)

```python
mu = z_sequence + self.mu_head(h)  # residual connection
```

During training, the transition loss uses the implicit shift target:
```python
# training.py:L1684
sq_err = (z_trans[:, 1:] - z_next_mu[:, :-1]).pow(2)
```

This means the target for position `t` is `z_trans[:, t+1]`, and the prediction is:
```python
z_next_mu[:, t] = z_trans[:, t] + mu_head(h[:, t])
```

So the loss becomes:
```python
sq_err[t] = (z_trans[t+1] - z_trans[t] - mu_head(h[t]))^2
```

This is correct — the model learns to predict the **delta** `z_{t+1} - z_t`. 

**But**: when `z_trans` is detached from `mu` (L1653), and the transition uses `mu` (deterministic) as input, the target `z_trans[:, 1:]` is the **same tensor** as the input `z_trans[:, :-1]` just shifted. Since `z_trans = mu.detach()`, the targets come from the VAE posterior. This is consistent.

**However**, if `phase2_transition_use_mu_target = False` (default False), then `z_trans = z_seq.detach()` where `z_seq = mu + std * noise`. The stochastic noise makes the input noisy, but the transition still uses a residual: `z_next_mu[t] = z_trans[t] + delta`. The target `z_trans[t+1]` also has noise. So the model tries to learn:

$$\delta_t = z_{t+1}^{noisy} - z_t^{noisy} = (\mu_{t+1} - \mu_t) + (\epsilon_{t+1} \sigma_{t+1} - \epsilon_t \sigma_t)$$

The noise difference `(ε_{t+1}σ_{t+1} - ε_tσ_t)` is **irreducible noise** that the model can never predict. This artificially inflates the transition loss floor and adds gradient noise.

**Impact**: With default settings (`use_mu_target=False`), the transition model trains on a noisier signal than necessary. The loss floor is ~2× higher than with `use_mu_target=True`, leading to slower convergence and noisy gradients.

**Fix**: Default `phase2_transition_use_mu_target` to `True` or add documentation that False is intentionally exploratory.

---

## 🔴 Bug 5: `value_z_loss` Computed on Stochastic `z_seq`, But `policy_z_loss` Uses Deterministic `mu`

**File**: [training.py:L1565-L1590](file:///d:/app/chess/chessgnn/training.py#L1565-L1590)

```python
# value_z uses SAMPLED z
z_flat = z_seq.reshape(B * T, -1)              # z_seq = mu + std * noise
values_z = self.model.value_head_z(z_flat)     # L1566

# policy_z uses DETERMINISTIC mu
mu_flat = mu.reshape(B * T, -1)                # L1590
policy_logits_z = self.model.policy_head_z(mu_flat, h_node_flat, masks_flat)  # L1600
```

At inference, both heads will receive the same type of input (either `mu` or `z_sampled`). The inconsistency means:
- `value_head_z` is trained on noisy inputs (`z = mu + noise`), so it learns to be noise-robust
- `policy_head_z` is trained on clean inputs (`mu`), so it may be sensitive to noise

If inference uses sampled `z` (which is standard VAE practice), the policy head sees distribution-shifted input it wasn't trained on. Conversely, if inference uses `mu`, the value head sees cleaner input than training → overconfident.

**Impact**: Train-inference distribution mismatch for one of the two heads. The value head evaluates states with noise it's used to, but the policy head gives move distributions it was never trained to produce under noise.

**Fix**: Use the same input for both: either both `mu` or both `z_seq`. Using `mu` for both is more stable.

---

## ⚠️ Bug 6: `_flatten_graph_seq_BT` Edge Remapping Assumes Single-Batch GNN Edges

**File**: [model.py:L418-L420](file:///d:/app/chess/chessgnn/model.py#L418-L420)

```python
b_idx = ei // 64    # batch item
sq_idx = ei % 64    # square
new_ei = (b_idx * T + t) * 64 + sq_idx
```

This assumes each graph in `graph_sequence[t]` has node indices in `[0, B*64)` where node `n` belongs to batch `b = n // 64`. This works correctly for PyG-style batched graphs where each sub-graph's nodes are packed contiguously with 64 nodes per graph.

**But**: if `edge_index` values exceed `B*64` (e.g., due to a data pipeline bug or a partially-constructed batch), `b_idx` could exceed `B-1`, and `new_ei` would point to nodes beyond `B*T*64`. The code has **no bounds check** here.

**Impact**: Silent corruption of the graph topology. The GNN would receive edges pointing to wrong nodes, producing meaningless attention patterns. No error would be raised — the output would simply be wrong.

**Fix**: Add assertion `assert ei.max() < B * 64, f"edge_index max {ei.max()} >= B*64={B*64}"`.

---

## ⚠️ Bug 7: `free_bits_kl_loss` Always Contributes ≥ `free_bits * d_z` Loss

**File**: [world_model_vae.py:L481-L483](file:///d:/app/chess/chessgnn/world_model_vae.py#L481-L483)

```python
kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
kl_clamped = torch.clamp(kl_per_dim, min=free_bits)
return kl_clamped.sum(dim=-1).mean()
```

When the true KL per dimension is very small (e.g., 0.01 nats), the clamp forces it to `free_bits = 2.0`. This means the **minimum KL loss** is always `2.0 * 256 = 512.0 nats`, regardless of how well the posterior matches the prior.

The intent of free-bits KL is to **not penalize dimensions that are already under the threshold** — i.e., the loss should be `max(kl_per_dim, 0)` for dimensions under threshold, not `max(kl_per_dim, free_bits)`.

The standard free-bits implementation (Kingma et al.) is:
```python
kl_clamped = torch.clamp(kl_per_dim, min=free_bits)
```
This is actually correct for **preventing posterior collapse** — it ensures the gradient pushes each dimension to at least `free_bits`. But it creates a **constant loss floor** of `free_bits * d_z` that never goes away, even at convergence. This floor:
- Inflates the reported KL metric
- Biases the `beta * kl` term in `vae_loss` to always be at least `beta * 512`
- Makes it impossible for the model to reach zero KL, which distorts the beta-warmup schedule

**Impact**: The KL loss floor dominates the VAE loss during early training when `recon` is high and `beta` is ramping up. The decoder sees an inflated KL penalty signal that doesn't reflect actual posterior-prior mismatch.

**Fix**: Use the "free nats" variant: `kl_loss = max(0, kl_per_dim.sum(-1).mean() - free_bits * d_z)`, or switch to per-dimension `max(0, kl_per_dim - free_bits)`.

---

## ⚠️ Bug 8: Diffusion Sampling Edge Index Not Rebased for Batched Inference

**File**: [model.py:L734-L738](file:///d:/app/chess/chessgnn/model.py#L734-L738)

```python
if edge_index is None:
    src = torch.arange(64, device=device).repeat_interleave(64)[:n_edges]
    dst = torch.arange(64, device=device).repeat(64)[:n_edges]
    edge_index = torch.stack([src, dst], dim=0)
```

When `B > 1`, this creates an `edge_index` with node indices in `[0, 63]`. But the denoiser's GNN backbone (`GraphDenoiser.forward`) reshapes `h_node` as `[B*64, d]` and uses `edge_index` for message passing across **all** `B*64` nodes.

With `edge_index` in `[0, 63]`, all edges point to nodes in the first graph only. Graphs 1 through B-1 have **no edges** — they receive no message passing, so the GNN layers are effectively identity mappings for them.

The DDPM/DDIM sampling code at [diffusion_decoder.py:L385](file:///d:/app/chess/chessgnn/diffusion_decoder.py#L385) passes this single-graph `edge_index` to the denoiser, which operates on `[B*64, d]` nodes.

**Impact**: When `B > 1`, only the first graph in the batch gets proper denoising. All other graphs get degraded output. This silently produces lower-quality diffusion samples for batched inference.

**Fix**: When creating the placeholder edge_index for `B > 1`, rebase for each graph:
```python
for b in range(B):
    src_b = src + b * 64
    dst_b = dst + b * 64
```

---

## ⚠️ Bug 9: Phase 2 Scheduler Steps Skipped When Optimizer Doesn't Step — LR Schedule Drifts

**File**: [training.py:L1942-1957](file:///d:/app/chess/chessgnn/training.py#L1942-L1957)

```python
if self._optimizer_stepped:
    if self._opt_stepped_in_epoch["vae"]:
        self.sched_vae.step()
    if self._opt_stepped_in_epoch["transition"]:
        self.sched_transition.step()
```

The `CosineAnnealingLR` scheduler is created with `T_max = phase2_epochs`. It expects `.step()` to be called exactly once per epoch. If an optimizer doesn't step in an epoch (e.g., due to NaN grads or curriculum skipping), the scheduler is not advanced.

For example, if transition is in the `vae_only` stage for 10 epochs, `sched_transition.step()` is never called during those 10 epochs. When transition activates at epoch 11, its scheduler is still at `last_epoch=0`, meaning it uses the full initial LR instead of the decayed value appropriate for epoch 11.

**Impact**: Components activated later in the curriculum see higher LRs than intended, which can cause gradient instability right when they're activated. The LR doesn't match the cosine decay position.

**Fix**: Always call `.step()` for all schedulers regardless of whether the optimizer stepped. `CosineAnnealingLR` doesn't modify parameters — it just adjusts the LR.

---

## ⚠️ Bug 10: `policy_head_z` Gets `h_node` from Encoder, Not From VAE Decoder

**File**: [training.py:L1593-L1600](file:///d:/app/chess/chessgnn/training.py#L1593-L1600)

```python
h_node_flat = h_node_seq.reshape(B * T, 64, self.model.d_node)
# ...
policy_logits_z = self.model.policy_head_z(mu_flat, h_node_flat, masks_flat)
```

`policy_head_z` is the **Phase 2** policy head operating on VAE latent `mu`. But `h_node_flat` comes from the **encoder** (`h_node_seq`), not from the VAE decoder.

At inference, if the policy head is used after dreaming (transition or diffusion), there won't be an encoder `h_node_seq` available — only the decoded/dreamed `z`. The `h_node` would need to come from the diffusion decoder or be reconstructed from `z` via the VAE decoder.

**Impact**: The `policy_head_z` is trained on encoder-quality `h_node` but at inference must use inferior decoder-quality `h_node`. This is a systematic train-inference gap.

This is **by design** (the encoder provides better node features), but at inference in the dreaming pipeline, encoder features aren't available.

---

## Summary Table

| # | Severity | Issue | Location |
|---|----------|-------|----------|
| 3 | 🔴 **Bug** | `scaler.unscale_()` batch → one inf skips ALL optimizer steps | training.py:L1860-1870 |
| 2 | 🔴 **Bug** | `mean_value`/`std_value` averaged over wrong axis (batch vs time) | model.py:L855-856 |
| 1 | 🔴 **Logic** | Transition NLL missing `log(2π)` → systematic loss scale bias | training.py:L1676, world_model_vae.py:L689 |
| 5 | 🔴 **Logic** | `value_z` uses stochastic `z_seq`, `policy_z` uses deterministic `mu` → distribution mismatch | training.py:L1565-1600 |
| 4 | ⚠️ **Logic** | Transition trains on noisy `z_seq` targets → irreducible noise floor | training.py:L1654 |
| 7 | ⚠️ **Logic** | `free_bits_kl_loss` creates permanent 512-nat loss floor | world_model_vae.py:L482 |
| 8 | ⚠️ **Bug** | Diffusion sampling edge_index not rebased for B>1 | model.py:L734-738 |
| 9 | ⚠️ **Logic** | Scheduler `.step()` skipped during curriculum → LR out of phase | training.py:L1942-1957 |
| 6 | ⚠️ **Guard** | No bounds check on edge remapping in `_flatten_graph_seq_BT` | model.py:L418-420 |
| 10 | ⚠️ **Design** | `policy_head_z` uses encoder `h_node` at train, unavailable at dream inference | training.py:L1593-1600 |
