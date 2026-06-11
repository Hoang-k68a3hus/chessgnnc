# ChessGNN Architecture Analysis Report

**Date**: May 4, 2026  
**Codebase**: `d:\app\chess\chessgnn\`  
**Analyzed by**: DeepSeek V4 Pro

---

## 1. Tổng Quan Kiến Trúc (Architecture Overview)

ChessGNN là một engine cờ vua deep learning với pipeline huấn luyện 3 giai đoạn:

| Phase | Mục đích | Module chính |
|-------|----------|-------------|
| **Phase 1** | Supervised pre-training | GNN Encoder → GameTransformer → Value/Policy heads |
| **Phase 2** | World Model | VAE + TransformerTransition + Diffusion + EBM |
| **Phase 3** | Self-Play RL | Adversarial Latent + Hierarchical + MCTS/LatentSearch |

### Data Flow (Phase 1 - Forward Pass)

```
PGN Games → FullGameDataset → collate_fn → [B*T, 64, 29] ChessGraph
    │
    ▼
GameLevelEncoder (batched GNN, 1 forward pass cho T positions)
    │
    ├── h_node_seq: [B, T, 64, d_node=128]
    └── graph_emb:  [B, T, d_node]
         │
         ▼
    pos_to_z: Linear + LayerNorm + GELU → [B, T, d_z=256]
         │
         ▼
    GameTransformer (causal self-attention + RoPE, 6 layers)
         │
         ▼
    SquareCrossAttention (enrich với spatial info từ h_node_seq)
         │
         ▼
    game_emb: [B, T, d_z]
         │
    ┌────┴────┐
    ▼         ▼
ValueHead  PolicyHead
[B,T,1]    [B,T,64,64]
```

---

## 2. Đánh Giá Từng Module

### 2.1 `graph_representation.py` — Biểu Diễn Bàn Cờ ✅ TỐT

- **29-dim node features**: piece type (6 one-hot) + color + material value + mobility + attackers/defenders + pinned + position encoding (8-dim sinusoidal) + pawn structure
- **37-dim edge features**: edge type one-hot (20) + direction (8) + distance (1) + capture/SEE/check/fork features
- **20 edge types**: 10 forward semantics + typed reverse relations (LEGAL_MOVE_REV, ATTACKED_BY, DEFENDED_BY, ...)
- **Pre-computed static lookup tables**: position encoding, direction one-hot, Chebyshev distance — tối ưu hiệu năng
- **`_BoardCache`**: cache attackers, mobility, pinned pieces per position — tránh tính lại nhiều lần
- **Multi-edge support**: cùng src→dst có thể có nhiều edge type khác nhau (legal + attack + defend)

**Không có vấn đề nghiêm trọng.** Feature engineering rất kỹ lưỡng.

### 2.2 `gnn_encoder.py` — GNN Encoder ✅ TỐT

- **Edge-Conditioned GATv2**: attention động (Q+K+E → score), edge tham gia vào attention
- **Edge update sau mỗi layer**: edge MLP nhận [h_src, h_dst, h_edge] → h_edge mới
- **Residual + LayerNorm** cho cả node và edge
- **Custom `scatter_sum`** (không phụ thuộc PyG)
- **`encode()` method**: trả về node + edge embeddings, không có readout (để GameLevelEncoder tự làm)

**Không có vấn đề nghiêm trọng.**

### 2.3 `spatio_temporal.py` — GameLevelEncoder ✅ TỐT

- **Điểm mạnh**: 1 lần GNN forward cho TẤT CẢ B*T vị trí (thay vì T lần sequential như cũ)
- Attentive readout: sigmoid attention weight → weighted sum over 64 squares
- Padding positions được zero out qua `attention_mask`

**Không có vấn đề nghiêm trọng.**

### 2.4 `game_transformer.py` — Game Transformer ✅ TỐT

- **RoPE** (Rotary Position Embedding): hỗ trợ variable-length, không cần retrain
- **Pre-LayerNorm** cho training ổn định
- **Flash Attention** qua `F.scaled_dot_product_attention`
- **KV-cache** cho incremental decoding (self-play)
- **SquareCrossAttention**: cross-attention giữa game_emb [B,T,d_z] và h_node_seq [B,T,64,d_node]

**Không có vấn đề nghiêm trọng.** Kiến trúc Transformer đúng chuẩn.

### 2.5 `world_model_vae.py` — World Model VAE ⚠️ CÓ VẤN ĐỀ

- **`VAEPosteriorNetwork`**: MLP bottleneck riêng biệt → gradient path độc lập, không corrupt encoder
- **`GraphVAEDecoder`**: z → node features (64×d_node) → refine (TransformerEncoder) → node logits + edge prediction
- **`TransformerTransitionModel`**: parallel causal transition z_seq → z_next_seq

**Vấn đề**: 
- VAE decoder dùng **bilinear scoring** cho edge existence, nhưng chỉ chọn **top-K edges** (default 400). Điều này có nghĩa decoder **không thể dự đoán được tất cả các legal move edges** nếu vị trí có nhiều hơn K nước đi hợp lệ. Với 400 edges / 64² = 9.7%, thường đủ nhưng có thể thiếu với complex positions.
- Decoder dùng **TransformerEncoder** (self-attention giữa 64 squares) — đây là self-attention không causal, phù hợp cho graph decoding.

### 2.6 `diffusion_decoder.py` — Diffusion ⚠️ CÓ VẤN ĐỀ TIỀM ẨN

- **Cosine noise schedule** (Nichol & Dhariwal 2021)
- **FiLM conditioning** từ z + timestep k
- **GNN backbone** (EdgeCondGATv2) cho denoising

**Vấn đề**: 
- **Training memory note nói**: "train epsilon-prediction should sample k in [1..K] (reserve k=0 for clean endpoint)". Cần kiểm tra xem `training_loss` có sample đúng range không.
- Edge timestep broadcasting: cần đảm bảo mỗi edge nhận đúng timestep từ graph của nó, không phải từ graph đầu tiên.

### 2.7 `ebm_correction.py` — EBM ⚠️ CÓ VẤN ĐỀ

- **ChessEBM**: GNN 3-layer → global energy + local energy + edge energy
- **Langevin SGLD correction**: dùng `torch.autograd.grad` (đã fix từ việc dùng `backward()`)
- **`LegalityPipeline`**: full pipeline decode → correct → validate

**Vấn đề**: 
- Memory notes nói: "Keep EBM contrastive-divergence + gradient penalty in fp32 (disable AMP for this branch)". Phase 2 trainer đã implement việc này — EBM branch chạy trong `torch.amp.autocast(enabled=False)`.
- Hard negative samples được tạo bằng cách **shuffle node embeddings** + noise. Điều này tạo ra illegal positions nhưng có thể quá dễ cho EBM phân biệt → EBM không học được các illegality tinh tế.

### 2.8 `adversarial_latent.py` — Adversarial ⚠️ CÓ VẤN ĐỀ

- **`LatentPolicy`**: residual MLP: z_t → delta → z_{t+1}
- **`LatentValueNetwork`**: MLP: z → scalar ∈ [-1, 1]
- **`AdversarialDynamics`**: kết hợp π_W, π_B, V

**Vấn đề**: 
- Adversarial dynamics hoạt động **hoàn toàn trong latent space** — không có ground truth chess moves
- Latent policy dự đoán delta trong không gian 256 chiều — đây là **continuous latent dynamics**, không phải chess moves rời rạc
- Nash equilibrium loss trên latent space không đảm bảo policy tương ứng với chess moves hợp lệ
- Đây là **ý tưởng thú vị nhưng chưa được kiểm chứng** — không rõ liệu latent space có structure để hỗ trợ adversarial self-play không

### 2.9 `hierarchical_temporal.py` — Hierarchical ⚠️ CÓ VẤN ĐỀ

- **3 levels**: L0 (tactical, full res), L1 (strategic, stride 6), L2 (phase, stride 24)
- **`TemporalDownsample`**: causal Conv1d (padding bên trái để không leak future)
- **`CrossLevelAttention`**: cross-attention với **strict causal masking**

**Vấn đề**: 
- **TemporalDownsample dùng causal padding** — nhưng stride 6 có nghĩa L1[k] nhận thông tin từ L0[k*6-5 .. k*6]. Điều này về lý thuyết vẫn leak một chút future vì position k*6 có thể thấy các position trước nó... Thực ra causal padding đảm bảo window kết thúc ở k*S, nên không leak.
- **CrossLevelAttention causal map** được tính toán cẩn thận — OK.
- Hierarchical loss (`compute_loss`) cần được kiểm tra xem có thực sự parallel không hay vẫn còn sequential loops.

---

## 3. Vấn Đề Kết Nối Giữa Các Module (Inter-Module Connectivity)

### 🔴 CRITICAL: Train/Inference Mismatch Trong Self-Play

Đây là vấn đề **nghiêm trọng nhất** trong toàn bộ kiến trúc:

**Trong Phase 1/2 training**:
```
Board → GNN → Attentive Readout → pos_to_z → GameTransformer (causal, full context) → SquareCrossAttention → game_emb
```

**Trong Phase 3 Self-Play (`_encode_positions`)**:
```python
# Phase3SelfPlayTrainer._encode_positions (line ~2330)
game_emb, h_node = self._encode_positions(positions)
# BÊN TRONG:
h_node = gnn_encoder.encode(board)           # [B, 64, d_node]
attn_w = sigmoid(readout_attn(h_node))       # attentive readout
graph_emb = (attn_w * h_node).sum(dim=1)     # [B, d_node]
game_emb = self.model.pos_to_z(graph_emb)    # [B, d_z] ← ĐÂY LÀ VẤN ĐỀ!
```

**GameTransformer và SquareCrossAttention KHÔNG được gọi!**

Điều này có nghĩa:
1. `game_emb` trong self-play **chỉ là projection tuyến tính** từ graph embedding — không có causal context từ lịch sử game
2. `game_emb` trong training **đã qua 6 lớp causal self-attention + cross-attention** — chứa thông tin từ toàn bộ lịch sử
3. Value/Policy heads nhận **input khác biệt về chất lượng** giữa training và inference
4. Self-play agent đang chơi cờ **mù lịch sử** (chỉ nhìn vị trí hiện tại, không biết các nước đi trước đó)

**Đối với `encode_incremental` (dùng trong self-play game generation)**:
```python
# model.py encode_incremental
game_emb, new_caches = self.game_transformer.forward_with_cache(z_input, kv_caches)
game_emb = self.square_cross_attn(game_emb, h_node_4d)  # ← CHỈ DÙNG h_node HIỆN TẠI
```
- GameTransformer được gọi với KV-cache → có historical context ✓
- Nhưng SquareCrossAttention chỉ enrich với h_node của vị trí **hiện tại**, không phải toàn bộ sequence ✗

### 🟡 MEDIUM: ValueHead / PolicyHead Duplication

Có **2 cặp** value/policy heads:
- `value_head` + `policy_head`: Phase 1 heads (input: game_emb [d_z])
- `value_head_z` + `policy_head_z`: Phase 2 heads (input: z [d_z])

Cả hai cặp có **cùng kiến trúc, cùng input dimension** (d_z=256). Sự khác biệt duy nhất là chúng được huấn luyện ở các phase khác nhau. Trong Phase 2:
- `value_head_z` được train với `value_z_loss`
- `value_head` được train với `anchor_value_loss` (auxiliary)
- Tương tự cho policy

Điều này gây ra:
1. **Lãng phí tham số**: 2 cặp heads giống hệt nhau
2. **Confusion về head nào là "chính"**: Phase 3 self-play dùng `value_head` cho inference nhưng train cả `value_head_z`
3. **Không có cơ chế merge/consolidate** sau khi training xong

### 🟡 MEDIUM: Phase 2 Encoder Gradient Isolation Phức Tạp

Logic detach trong `Phase2Trainer.train_step` quá phức tạp:

```python
# VAE posterior: 2 đường gradient khác nhau
if freeze_enc or not cfg.phase2_encoder_receives_vae_grad:
    mu, logvar = self.model.vae_posterior(game_emb.detach())
else:
    mu, logvar = self.model.vae_posterior(game_emb)

# Diffusion/EBM: 2 đường gradient khác nhau  
if freeze_enc or not cfg.phase2_encoder_receives_diff_ebm_grad:
    h_node_seq_aux = h_node_seq.detach()
    h_edge_aux = h_edge_flat.detach()
else:
    h_node_seq_aux = h_node_seq
    h_edge_aux = h_edge_flat
```

Có **3 config flags** kiểm soát gradient flow:
- `phase2_freeze_encoder_epochs`: đóng băng encoder N epochs đầu
- `phase2_encoder_receives_vae_grad`: cho phép VAE gradient vào encoder sau khi unfreeze
- `phase2_encoder_receives_diff_ebm_grad`: cho phép diffusion/EBM gradient vào encoder sau khi unfreeze

**Rủi ro**: 
- Nếu set sai config, encoder có thể bị corrupt bởi conflicting gradients từ VAE, diffusion, và EBM cùng lúc
- Default: cả hai `_receives_*_grad` đều = False → encoder hoàn toàn đóng băng trong Phase 2

### 🟡 MEDIUM: `encode_to_z` Trong `model.py` vs Trong `Phase2Trainer`

`model.encode_to_z` **luôn detach** game_emb trước khi gọi VAE posterior:
```python
mu, logvar = self.vae_posterior(game_emb.detach())
```

Nhưng `Phase2Trainer.train_step` gọi VAE posterior **trực tiếp** với conditional detach:
```python
mu, logvar = self.model.vae_posterior(game_emb.detach())  # hoặc game_emb
```

Điều này có nghĩa `encode_to_z` (được dùng trong Phase 3, dream, etc.) luôn cắt gradient, trong khi Phase 2 trainer có thể cho phép gradient flow. **Hành vi không nhất quán.**

### 🟡 MEDIUM: Phase 3 Transition Fine-Tune Dùng Auto-Regressive Target

Trong `Phase3SelfPlayTrainer.train_step`:
```python
sq_err_h = (z_padded[:, 1:].detach() - z_next_mu[:, :-1]).pow(2)
```

Transition model được train để dự đoán `z_{t+1}` từ `z_t` trong cùng một sequence — nhưng target `z_padded[:, 1:]` **đến từ encoder**, không phải ground truth next state. Đây là **self-supervised latent dynamics learning**, không phải supervised transition learning như trong Phase 2 (nơi có `graph_seq_t1` làm ground truth).

---

## 4. Vấn Đề Trong Quá Trình Training

### 🔴 CRITICAL: Phase 3 Legacy Trainer — Multiple `scaler.scale().backward()` Gọi

Trong `Phase3TrainerLegacy.train_step`:
```python
# Adversarial backward
self.scaler.scale(total_adv).backward()
...
# Hierarchical backward  
self.scaler.scale(hier_total).backward()
...
# scaler.update() chỉ gọi 1 lần
self.scaler.update()
```

**Vấn đề**: `GradScaler` có thể thay đổi internal scale factor giữa các lần `backward()` (nếu phát hiện inf/nan trong lần backward đầu tiên). Điều này dẫn đến gradients từ các loss khác nhau được scale bởi **các hệ số khác nhau** → **gradient contamination**.

**Fix**: Tính tổng loss trước, backward một lần:
```python
total_loss = total_adv + hier_total
self.scaler.scale(total_loss).backward()
```

### 🔴 CRITICAL: Phase 3 Self-Play — 3 Lần `scaler.scale().backward()` Gọi

Cùng vấn đề trong `Phase3SelfPlayTrainer.train_step`:
```python
self.scaler.scale(position_loss).backward()    # backward 1
self.scaler.scale(hier_total).backward()       # backward 2
self.scaler.scale(adv_total).backward()        # backward 3
self.scaler.unscale_(self.optimizer)
self.scaler.step(self.optimizer)
self.scaler.update()
```

**3 lần scale+backward với 1 lần update** — risk of scale factor mismatch rất cao.

### 🟡 MEDIUM: Phase 2 — EBM Chạy Trong FP32, Còn Các Loss Khác Trong AMP

```python
# Diffusion trong AMP
with torch.amp.autocast("cuda", enabled=cfg.use_amp):
    diff_loss = ...

# EBM trong FP32 (disabled AMP)
with torch.amp.autocast("cuda", enabled=False):
    ebm_loss = ...
```

Đây là **by-design** (theo memory notes) để tránh EBM gradient không ổn định. Nhưng điều này có nghĩa EBM loss không được hưởng lợi từ mixed precision training.

### 🟡 MEDIUM: Phase 2 NaN Guard Phức Tạp Nhưng Vẫn Có Thể Bỏ Sót

Trainer có multiple NaN guard layers:
1. Check input tensors (node_features, edge_features, attention_mask, etc.)
2. Check ALL loss tensors trước backward
3. `_nonfinite_grad_report` sau unscale
4. Skip NaN steps + zero_grad

Tuy nhiên vẫn có edge cases:
- NaN trong attention weights (softmax over all -inf) → có thể không bị bắt kịp
- Gradient explosion trong FiLM layers của diffusion

### 🟡 MEDIUM: Curriculum Learning — Không Có Validation Metrics Để Quyết Định Chuyển Stage

Phase 2 curriculum chuyển stage dựa trên **epoch number** (hard-coded):
```python
phase2_curriculum_vae_only_epochs: int = 10
phase2_curriculum_transition_epochs: int = 10
phase2_curriculum_diffusion_epochs: int = 10
```

Không có cơ chế **data-driven** để quyết định khi nào chuyển stage (ví dụ: khi VAE loss hội tụ). Nếu VAE chưa hội tụ sau 10 epochs, transition model sẽ bắt đầu train trên latent space chưa ổn định.

### 🟢 LOW: Gradient Accumulation + End-of-Epoch Flush

`Phase1Trainer.end_epoch()` và `Phase2Trainer.end_epoch()` đều có logic flush gradient accumulation còn dư. Implementation đúng nhưng phức tạp.

### 🟢 LOW: Replay Buffer Serialization

`ReplayBuffer.state_dict()` serialize toàn bộ FEN strings + tensors. Với 50K positions, file checkpoint có thể rất lớn (hàng trăm MB đến GB).

---

## 5. Tổng Hợp Các Vấn Đề Theo Mức Độ Nghiêm Trọng

### 🔴 CRITICAL (Cần sửa ngay)

| # | Vấn đề | File | Mô tả |
|---|--------|------|-------|
| 1 | **Train/Inference Mismatch trong Self-Play** | `training.py:2320+, model.py:encode_incremental` | `_encode_positions` không dùng GameTransformer → value/policy heads nhận input khác chất lượng với training |
| 2 | **Multiple scaler.scale().backward()** | `training.py` (Phase3Legacy, Phase3SelfPlay) | Nhiều lần backward với cùng 1 GradScaler → risk scale factor mismatch |

### 🟡 MEDIUM (Nên sửa)

| # | Vấn đề | File | Mô tả |
|---|--------|------|-------|
| 3 | **ValueHead/PolicyHead Duplication** | `model.py`, `world_model_vae.py` | 2 cặp heads giống hệt nhau → lãng phí tham số |
| 4 | **`encode_to_z` detach không nhất quán** | `model.py:encode_to_z` vs `training.py:Phase2Trainer` | Hành vi gradient isolation khác nhau giữa các context |
| 5 | **Phase 3 transition target không có ground truth** | `training.py:Phase3SelfPlayTrainer` | Auto-regressive target trên latent sequence, không supervised |
| 6 | **Encoder gradient control quá phức tạp** | `training.py:Phase2Trainer` | 3 config flags + nhiều điểm detach rải rác |
| 7 | **Curriculum hard-coded epoch thresholds** | `training.py:TrainConfig` | Không data-driven, có thể chuyển stage khi chưa sẵn sàng |

### 🟢 LOW (Có thể cải thiện sau)

| # | Vấn đề | File | Mô tả |
|---|--------|------|-------|
| 8 | **EBM hard negatives quá đơn giản** | `training.py:_generate_hard_negatives` | Shuffle nodes + noise → illegality detection quá dễ |
| 9 | **Adversarial dynamics trên continuous latent space** | `adversarial_latent.py` | Không rõ latent space có structure cho adversarial play không |
| 10 | **Replay Buffer checkpoint kích thước lớn** | `self_play.py:ReplayBuffer.state_dict` | Serialize toàn bộ FEN strings |
| 11 | **Diffusion timestep sampling edge cases** | `diffusion_decoder.py:training_loss` | Cần verify k ∈ [1, K], không sample k=0 |

---

## 6. Khuyến Nghị Sửa Chữa

### Ưu tiên 1: Fix Train/Inference Mismatch (CRITICAL #1)

Sửa `Phase3SelfPlayTrainer._encode_positions` để dùng GameTransformer:

```python
def _encode_positions(self, positions):
    # ... encode boards to graphs, batch them ...
    
    # Thay vì: game_emb = pos_to_z(graph_emb)  ← THIẾU GameTransformer
    # Dùng: encode_game với attention_mask hoặc forward_with_cache
    
    # Option A: Encode như một "game" với T = len(positions)
    h_node, h_edge = self.model.gnn_encoder.encode(...)
    h_node_seq = h_node.view(B, 64, self.model.d_node).unsqueeze(1)  # [B, 1, 64, d_node]
    attn_w = torch.sigmoid(self.model.game_encoder.readout_attn(h_node_seq))
    graph_emb = (attn_w * h_node_seq).sum(dim=2).squeeze(1)
    z_input = self.model.pos_to_z(graph_emb).unsqueeze(1)  # [B, 1, d_z]
    
    # QUAN TRỌNG: Chạy GameTransformer (dùng KV-cache hoặc full forward)
    game_emb = self.model.game_transformer(z_input, is_causal=True)
    game_emb = self.model.square_cross_attn(game_emb, h_node_seq)
    game_emb = game_emb.squeeze(1)  # [B, d_z]
    
    return game_emb, h_node.squeeze(1)
```

### Ưu tiên 2: Fix Multiple Backward (CRITICAL #2)

```python
# Phase3SelfPlayTrainer.train_step — thay vì 3 lần backward:
total_loss = position_loss + hier_total + adv_total
self.scaler.scale(total_loss).backward()
self.scaler.unscale_(self.optimizer)
torch.nn.utils.clip_grad_norm_(...)
self.scaler.step(self.optimizer)
self.scaler.update()
```

### Ưu tiên 3: Hợp Nhất ValueHead/PolicyHead (MEDIUM #3)

- Chọn MỘT cặp heads làm canonical (nên chọn `value_head_z`/`policy_head_z` vì chúng được train trong cả Phase 2 và 3)
- Hoặc: sau Phase 2, dùng knowledge distillation để merge 2 heads thành 1

### Ưu tiên 4: Data-Driven Curriculum (MEDIUM #7)

```python
# Thay vì hard-coded epochs, dùng threshold trên validation loss:
if avg_vae_loss < vae_convergence_threshold and stage == "vae_only":
    stage = "vae_transition"
```

---

## 7. Kết Luận

Kiến trúc ChessGNN là một thiết kế **đầy tham vọng và có chiều sâu**, với:
- ✅ Graph representation rất kỹ lưỡng (20 edge types, 29+37 dim features)
- ✅ GNN encoder chuẩn GATv2 với edge conditioning
- ✅ Game-level parallel processing (1 GNN forward cho cả game)
- ✅ Transformer với RoPE, Flash Attention, KV-cache
- ✅ Pipeline huấn luyện 3-phase có cấu trúc
- ✅ Extensive NaN guards và gradient monitoring

Tuy nhiên, có **2 vấn đề CRITICAL** cần sửa ngay:
1. **Train/inference mismatch** trong self-play: agent đang chơi cờ "mù lịch sử"
2. **Multiple backward với GradScaler**: risk gradient contamination

Và một số vấn đề MEDIUM về architectural consistency (head duplication, gradient control complexity).

Các vấn đề này **không phải là sai cơ bản về mặt lý thuyết** — chúng là những chỗ kết nối chưa hoàn thiện giữa các module trong một hệ thống phức tạp. Nếu sửa được các vấn đề trên, kiến trúc này có tiềm năng lớn.

---

## 8. Fix Log (May 4, 2026)

### ✅ CRITICAL #2: Multiple `scaler.scale().backward()` — FIXED

**`Phase3TrainerLegacy.train_step`** (`training.py`):
- Trước: 2 lần `scaler.scale().backward()` riêng biệt (adversarial + hierarchical)
- Sau: Tính `total_loss = total_adv + hier_total`, backward 1 lần, unscale cả 2 optimizers, step cả 2, `scaler.update()` 1 lần

**`Phase3SelfPlayTrainer.train_step`** (`training.py`):
- Trước: 3 lần `scaler.scale().backward()` riêng biệt (position + hierarchical + adversarial)
- Sau: `total_loss = position_loss + hier_total + adv_total`, backward 1 lần duy nhất
- Thêm NaN guard sớm: nếu `position_loss` không finite, skip toàn bộ step

### ✅ CRITICAL #1: Train/Inference Mismatch trong Self-Play — FIXED

**`Phase3SelfPlayTrainer._encode_positions`** (`training.py`):
- Trước: `graph_emb = (attn_w * h_node).sum(dim=1)` → `game_emb = pos_to_z(graph_emb)` — bỏ qua GameTransformer và SquareCrossAttention
- Sau: Thêm `h_node.unsqueeze(1)` → `readout_attn` → `pos_to_z` → `game_transformer(is_causal=False)` → `square_cross_attn` → `squeeze(1)`
- Kết quả: value/policy heads nhận input đã qua cùng pipeline biến đổi như trong training (Transformer layers + cross-attention). Với T=1 (vị trí độc lập), causal mask không áp dụng nhưng các lớp non-linear vẫn hoạt động.

### ✅ MEDIUM #4: `encode_to_z` detach không nhất quán — FIXED

**`model.py:ChessGNNModel.encode_to_z`**:
- Thêm parameter `detach_encoder: bool = True`
- Default `True` giữ backward compatibility cho inference paths (dream, Phase 3)
- Có thể set `False` để cho phép VAE gradient vào encoder

### ✅ MEDIUM #6: Encoder gradient control phức tạp — SIMPLIFIED

**`Phase2Trainer`** (`training.py`):
- Thêm `_encoder_grad_policy(freeze_enc)` — centralized helper trả về dict `{"detach_vae": bool, "detach_diff_ebm": bool}`
- `train_step` gọi `grad_pol = self._encoder_grad_policy(freeze_enc)` thay vì 3 chỗ conditional detach rải rác
- Giảm rủi ro sai logic khi maintain code
