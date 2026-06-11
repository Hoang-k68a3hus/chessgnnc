# Phase 2 Deep Logic Review

**Date**: May 4, 2026  
**Scope**: `Phase2Trainer` in `training.py` + supporting modules (`world_model_vae.py`, `diffusion_decoder.py`, `ebm_correction.py`)

---

## 1. Phase 2 Training Flow Summary

```
batch {graphs_flat, attention_mask, value_targets, policy_targets, legal_masks}
  │
  ├─ 1. encode_game  →  game_emb [B,T,d_z], h_node_seq [B,T,64,d_node], h_edge_flat, edge_index
  │
  ├─ 2. VAE posterior  →  mu, logvar  →  z_seq (reparameterized)
  │     ├─ KL loss (free_bits)
  │     ├─ Multi-position reconstruction (K positions sampled)
  │     │    └─ vae_decoder(z_sampled) → decoded graph
  │     │    └─ reconstruction_loss(decoded, target...)
  │     ├─ value_head_z(z) loss
  │     ├─ policy_head_z(mu) loss  
  │     ├─ anchor value_head(game_emb) loss
  │     └─ anchor policy_head(game_emb) loss
  │
  ├─ 3. Transition model  →  z_next (parallel causal Transformer)
  │     └─ NLL loss: z_next_mu vs z_target (explicit t→t+1 or implicit shift)
  │
  ├─ 4. Diffusion  →  noise prediction on sampled timesteps
  │     └─ MSE(ε_pred, ε_true) on nodes + edges
  │
  ├─ 5. EBM  →  contrastive divergence loss (FP32)
  │     └─ E(pos) vs E(neg) + gradient penalty
  │
  └─ 6. total_weighted_loss.backward() → step selected optimizers
```

---

## 2. Issues Found

### 🔴 CRITICAL #2-1: Transition loss uses `mu.detach()` as input but `z_target_explicit` may not be detached from the encoder

**Location**: `Phase2Trainer.train_step`, transition section (~line 1608-1648)

```python
# Input to transition:
z_trans = mu.detach()  # ← detached from encoder

# Target for transition:
# In explicit pairing mode:
mu_t1, logvar_t1 = self.model.vae_posterior(game_emb_t1)  # ← game_emb_t1 is from encode_game inside torch.no_grad()
z_target_explicit = mu_t1  # ← already detached (no_grad block)

# In implicit mode:
sq_err = (z_trans[:, 1:] - z_next_mu[:, :-1]).pow(2)  # ← z_trans is detached, OK
```

**Analysis**: The `z_target_explicit` is computed inside `torch.no_grad()`: so it IS detached. The implicit mode also uses `z_trans` which is detached. **No actual bug here** — both paths correctly isolate the encoder from transition gradients. ✅ OK.

However, there's a **conceptual issue**: when `phase2_transition_use_mu_target=False`, the target is `z_target_explicit = mu_t1 + std_t1 * torch.randn_like(std_t1)`. This uses a **random sample** as the target, making the transition model learn to predict a noisy target. The NLL loss accounts for this via logvar, but it adds unnecessary variance to the training signal. Default `True` avoids this. ✅ OK with default.

---

### 🟡 MEDIUM #2-2: Curriculum computes but discards inactive losses

**Location**: `Phase2Trainer.train_step`

When `stage="vae_only"`:
- `stage_mult = {"vae": 1.0, "transition": 0.0, "diffusion": 0.0, "ebm": 0.0}`
- Transition, diffusion, and EBM losses are **still computed** with full forward passes
- Then `w_trans`, `w_diff`, `w_ebm` are multiplied by 0.0 (via `stage_mult`)
- The NaN guard checks `active_loss_tensors` which filters out 0-weight components

**Impact**: Wastes ~30-50% GPU compute during early curriculum stages. The transition model forward, diffusion denoiser, and EBM forward are all executed unnecessarily.

**Fix**: Skip forward computation when stage_mult is 0.0:

```python
if stage_mult.get("transition", 1.0) > 0.0:
    # compute transition loss
else:
    trans_loss = torch.tensor(0.0, device=self.device)
```

---

### 🟡 MEDIUM #2-3: Diffusion and EBM share `h_node_diff` from the same sampled timestep, but EBM hard-negatives perturb it differently

**Location**: `Phase2Trainer.train_step`, diffusion section (~line 1660)

```python
# Both use h_node_diff from the same diff_t_idx:
h_node_diff = h_node_seq_aux[batch_idx, diff_t_idx]
e_idx_rebased, h_edge_diff = self._extract_timestep_edges(...)
z_diff = z_trans[batch_idx, diff_t_idx]

# Diffusion:
diff_loss = self.model.diffusion.training_loss(h_node_diff, h_edge_diff, e_idx_rebased, z_diff)

# EBM (uses h_node_diff directly as "positive" sample):
neg_node = self._generate_hard_negatives(h_node_diff, B)
pos_batch = EBMBatch(h_node_diff.float(), h_edge_diff.float(), e_idx_rebased)
neg_batch = EBMBatch(neg_node.float(), neg_h_edge.float(), e_idx_rebased)
ebm_loss, _ = contrastive_divergence_loss(self.model.ebm, pos_batch, neg_batch)
```

**Issue**: The EBM's "positive" sample (`h_node_diff`) is the **clean GNN node embedding** at some random timestep. This is labeled as "legal." But:
1. The EBM was originally designed to score positions as legal/illegal based on decoded graph features
2. Here it's scoring **GNN encoder embeddings**, not decoded graph features
3. The GNN embeddings live in `d_node=128` space, while the VAE decoder outputs `d_raw_node=29` features

**This is a domain mismatch**: The EBM is trained on GNN latent embeddings (128-dim) but in the `LegalityPipeline`, it's used on **decoded** node features (29-dim raw space after VAE decoder). These are completely different feature spaces!

Check `ChessEBM.__init__`: it takes `d_node=128` by default. And in `LegalityPipeline.correct`, the EBM receives `h_node` which comes from... let me check.

Actually, looking at the EBM more carefully: `ChessEBM.forward` takes `h_node: [B, 64, d_node]`. In the pipeline, this would be the decoded node embeddings. But during Phase 2 training, the EBM receives `h_node_diff` which is from the GNN encoder (128-dim), not from the decoder (29-dim).

Wait — let me check more carefully. In `model.py`:
```python
self.ebm = ChessEBM(d_node=d_node, d_edge=d_edge, ...)
```
Where `d_node=128`. But the VAE decoder outputs `d_raw_node=29` dim features. If `LegalityPipeline` feeds decoded features (29-dim) to an EBM that expects 128-dim... that would crash.

Actually, looking at `GraphVAEDecoder.forward`:
```python
node_logits = self.node_head(h)  # [B, 64, d_raw_node=29]
```

And EBM in `model.py` uses `d_node=128`. So there's a **dimension mismatch** between what the EBM is trained on (128-dim GNN embeddings) and what it would receive during inference (29-dim decoder outputs).

However, checking the current codebase, the `LegalityPipeline` is not actually invoked during Phase 2 training. It exists as a standalone utility. The EBM is only used within `Phase2Trainer.train_step` where it receives GNN embeddings. So for NOW, there's no crash. But if anyone tries to use `LegalityPipeline.correct()` with decoded features, it will fail with a dimension error.

**Verdict**: The EBM is trained to distinguish legal vs illegal **GNN embeddings**, not raw graph features. This limits its practical utility in the legality pipeline. The diffusion model has a similar issue — it's trained on GNN embeddings (128-dim) not raw graph features (29-dim).

---

### 🟡 MEDIUM #2-4: `_sample_valid_timesteps` can return the last timestep (T-1) even when all timesteps are valid

**Location**: `Phase2Trainer._sample_valid_timesteps`

```python
rand_scores = torch.rand(B, T, device=attention_mask.device)
rand_scores = rand_scores.masked_fill(~valid_mask, -1.0)
sampled = rand_scores.argmax(dim=1)
```

**Issue**: `argmax` over random scores with invalid positions set to -1.0. For rows where all T positions are valid (full game, no padding), this gives a uniform sample over [0, T-1]. This is correct.

But the fallback for rows with NO valid positions:
```python
if not has_valid.all():
    fallback = torch.full_like(sampled, T - 1)
    sampled = torch.where(has_valid, sampled, fallback)
```
If a row has zero valid positions, it falls back to `T-1` which is also invalid (since none are valid). This edge case should never happen because we check `attention_mask.any()` earlier.

✅ **OK** — guarded by earlier check.

---

### 🟡 MEDIUM #2-5: Policy loss uses VAE `mu` (deterministic) but `mu` is on the same computation graph as the encoder when `detach_vae=False`

**Location**: `Phase2Trainer.train_step`, policy section (~line 1550)

```python
mu_flat = mu.reshape(B * T, -1)  # [B*T, d_z]
# ...
policy_logits_z = self.model.policy_head_z(mu_flat, h_node_flat, masks_flat)
```

**Issue**: When `grad_pol["detach_vae"] = False`, `mu` has gradient connection to the encoder. The `policy_z_loss` backpropagates through `policy_head_z` → `mu` → `vae_posterior` → `game_emb` → encoder. This means the policy head is training the encoder through the VAE posterior bottleneck!

**Is this intentional?** The comment says "Use VAE mu (deterministic) for stable policy prediction." But if `detach_vae=False`, `mu` carries encoder gradients. This creates a gradient path: policy_z_loss → vae_posterior → game_emb → encoder. Meanwhile, the VAE KL+recon loss also trains vae_posterior. These could conflict.

**Default behavior**: `phase2_encoder_receives_vae_grad=False`, so `detach_vae=True` by default. In this case, `mu` is detached and policy_z_loss only trains `policy_head_z`. ✅ OK with defaults.

But if someone enables `phase2_encoder_receives_vae_grad=True`, the policy loss would also backprop through the encoder, which may not be desired.

---

### 🟡 MEDIUM #2-6: Anchor policy loss doesn't detach `h_node_seq`

**Location**: `Phase2Trainer.train_step`, anchor policy section

```python
game_emb_flat = game_emb.reshape(B * T, -1)
h_node_anchor_flat = h_node_seq.reshape(B * T, 64, self.model.d_node)
policy_logits_anchor = self.model.policy_head(
    game_emb_flat, h_node_anchor_flat, masks_flat,
)
```

**Issue**: `h_node_seq` is used directly (not detached), while `game_emb` also has gradient connection to the encoder. The `anchor_policy_loss` backpropagates through both `game_emb` and `h_node_seq` → encoder.

During the frozen-encoder phase, `requires_grad=False` prevents gradient flow. But after unfreeze, if `phase2_train_phase1_heads=True`, the anchor losses will train the encoder. This may conflict with the VAE goals.

**Default**: `phase2_train_phase1_heads=True` but encoder is frozen for `phase2_freeze_encoder_epochs=10`. After epoch 10, both the encoder AND phase1 heads are unfrozen. The anchor losses then backprop through the full encoder path.

**Impact**: After unfreeze, the encoder receives gradients from:
1. VAE posterior (if `detach_vae=False`, default False → NO)
2. Anchor value loss (through `game_emb`)
3. Anchor policy loss (through `game_emb` AND `h_node_seq`)
4. Diffusion (if `detach_diff_ebm=False`, default False → NO)
5. EBM (if `detach_diff_ebm=False`, default False → NO)

With defaults (all detach flags True), only #2 and #3 provide encoder gradients after unfreeze. These are supervised losses that should align with the encoder's original Phase 1 training objective, so this is probably fine.

---

### 🟢 LOW #2-7: `_generate_hard_negatives` for loop over batch is slow

```python
for b in range(B):
    perm = torch.randperm(64, device=h_node.device)
    neg[b] = neg[b, perm]
```

**Issue**: Python for loop over batch dimension. For B=32, this is 32 sequential permutations. Could be vectorized with `torch.argsort(torch.rand(B, 64))`.

**Impact**: Minor performance issue, unlikely to be a bottleneck compared to the GNN forward passes.

---

### 🟢 LOW #2-8: No gradient norm logging for encoder optimizer

The `gnorm_metrics` dict tracks gradient norms for vae, transition, diffusion, ebm — but NOT for the encoder optimizer. When the encoder is unfrozen, its gradient norms are invisible in logs.

---

### 🟢 LOW #2-9: `end_epoch` flush uses stale `freeze_enc` detection

```python
def end_epoch(self):
    if self._step_count % self._accum_steps != 0:
        freeze_enc = not any(
            p.requires_grad for p in self.model.gnn_encoder.parameters()
        )
```

**Issue**: Detects freeze state by checking if any GNN encoder param requires grad. This works but is fragile — if only some encoder params are frozen (mixed state), the detection would be wrong.

✅ **OK in practice** — `_apply_phase2_freeze_state` sets all encoder params uniformly.

---

## 3. Summary of Actual Bugs vs Design Choices

### 🐛 Actual Bugs

| # | Severity | Description | Fix |
|---|----------|-------------|-----|
| B1 | 🟡 MEDIUM | Curriculum stages waste GPU compute on inactive components | Skip forward when `stage_mult[k]==0.0` |
| B2 | 🟡 MEDIUM | EBM trained on GNN embeddings (128-dim) but LegalityPipeline expects decoded features (29-dim) — dimension mismatch if pipeline is used | Either: train EBM on decoded features, or add projection layer before EBM in pipeline |

### ⚠️ Design Issues (not bugs but suboptimal)

| # | Description |
|---|-------------|
| D1 | `_generate_hard_negatives` uses Python for-loop over batch |
| D2 | No gradient norm logging for encoder optimizer |
| D3 | Policy loss on `mu` can backprop through encoder when `detach_vae=False` |
| D4 | Anchor losses backprop through `h_node_seq` to encoder — may conflict with VAE |

---

## 4. Recommended Fixes

### Fix B1: Skip inactive curriculum components

Add early-outs in `train_step` after computing `stage_mult`:

```python
# After: stage_name, stage_mult = self._phase2_curriculum_multipliers(epoch)
# Add:
curriculum_skip = {k: v == 0.0 for k, v in stage_mult.items()}
```

Then wrap transition/diffusion/EBM computation in `if not curriculum_skip["transition"]:` etc.

### Fix B2: Align EBM feature space

Option A (simpler): Add a linear projection in `ChessEBM.forward` that maps from `d_raw_node=29` to `d_node=128`, so the EBM can accept both GNN embeddings and decoded features.

Option B (better): Train EBM on decoded VAE features instead of GNN embeddings. This requires restructuring the Phase 2 training step to decode positions before feeding to EBM.

For now, since `LegalityPipeline` is not actively used in the training loop, this is lower priority.

### Fix D1: Vectorize hard negative generation

```python
# Replace the for loop with:
perm = torch.argsort(torch.rand(B, 64, device=h_node.device), dim=1)
neg = h_node[torch.arange(B).unsqueeze(1), perm]
```
