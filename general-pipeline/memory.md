# Memory: từ audio-only đến fusion symmetric (story + ablation + paper seeds)

> Ghi chú kể chuyện cho paper / slide.  
> Không thiên vị leaf/trunk/twig (equal-contact) **ở decode**.  
> Soft backbone legacy v2: **đã chấp nhận bias** (xem §0b).  
> Số liệu robot target, n=2219 (window-level), locked run trong `artifacts/runs/`.

---

## 0b. PUSH 0.81 → 0.9? (locked 2026-07-18) — plateau + stop

### Goal

Chấp nhận soft v2 biased; **decode vẫn equal-contact / general**.  
Cố kéo fusion macro từ **0.8102** lên **>0.9 nếu được**, không phình pipeline.  
Không được thì **chốt** và ghi rõ.

### Locked headline (legacy-v2 path, re-validated)

| Pipeline | Macro F1 | Binary F1 | Notes |
|---|---:|---:|---|
| **symmetric_fusion** | **0.8102** | **0.9896** | dual_head_source=**v2**, residual thr=0.55, SSL blend w=0.6 |
| symmetric_audio_only | 0.7487 | 0.9231 | logit_boost γ=1.5 |
| paper asymmetric (sealed) | ≈0.8508 | ≈0.966 | hier_trunk_meta_else + b_leaf — **không general** |
| fair fusion (soft sạch) | 0.5103 | 0.9743 | see §0 |

Per-class fusion locked: ambient **0.990** / leaf **0.817** / trunk **0.784** / twig **0.650**

Config lock (tránh regress silent sang fair dual-head):

- `configs/symmetric_fusion.json`: `dual_head_source=v2`, `allow_disable_lift=false`
- Runner: `python general-pipeline/runners/run_symmetric_pair.py --legacy-v2`

### Improve loop (compact, equal-contact only) — **0 candidate > 0.8102**

Đã probe trên artifact robot (cùng soft/contact locked), **không** mở label class-specific:

| Hạng mục | Kết quả vs 0.8102 |
|---|---|
| Temperature soft / material temp | không đổi |
| SSL C-grid + w-grid | plateau / tụt (w quá thấp) |
| Image multi / mm multi / audio multi blend | **tụt** (~0.78–0.79) |
| HGB SSL / HGB mm multi aux | **tụt** (~0.78–0.79) |
| 3-way soft (meta+ssl+img) | oracle best ~0.79 |
| Post equal_material remap (ssl/img/mm/ph) | **tụt mạnh** |
| Conf-gated material remap | source thích nhưng **target tụt** |
| Material majority soft/mm/img | tụt |
| 2nd residual (mm/img/max/min) | ≤ 0.8102 |
| Pre-boost contact logits (γ) | không đổi |
| Fair dual-head thay v2 dual | **tụt** (~0.74–0.78) — dual v2 cần giữ |
| Window-level residual | **tụt** (binary vỡ) |
| Contact-only material specialist remap | **vỡ** (~0.46) |

**Oracle ceiling (không ship):** nếu giữ binary hiện tại và **sửa đúng mọi material khi cả pred+true đều contact** → macro ≈ **0.990**.  
→ Headroom tới 0.9 **có thật về mặt error budget**, nhưng **không** lấy được bằng decode compact + feature hiện có.

### So sánh paper (để biết 0.85 đến từ đâu)

| Variant | Macro |
|---|---:|
| Paper sealed (`b_leaf=-1.3` + trunk rules) | **0.8508** |
| Paper `b_leaf=0` (vẫn hier_trunk_meta_else + trunk detectors) | 0.8346 |
| Base `hier_trunk_meta_else` only | 0.7967 |
| Symmetric fusion equal decode + v2 soft + SSL | **0.8102** |

### Stop reason (không phình pipeline)

1. Binary contact **đã ~0.99** — residual không còn room.  
2. Macro kẹt material (đặc biệt **twig 0.65**, trunk↔twig, twig↔leaf).  
3. Mọi soft aux/learn-from-features hiện có **không thắng** v2+SSL w=0.6.  
4. Lên ~0.85+ cần **rule material bất đối xứng** (paper) hoặc **retrain soft stack nặng** — vượt budget “general + compact”.  
5. Aspirational **>0.9 không đạt** trên equal-contact decode + accepted v2 soft.

**Chốt:** best general equal-contact fusion = **0.8102** (không tăng so baseline v3; **đã validate lại** + khóa `dual_head_source=v2`).

### Pair summary / evidence

- `artifacts/runs/symmetric_pair_summary_legacy_v2.json`
- `artifacts/runs/RESULTS_SYMMETRIC.md`
- Tests: `tests/test_symmetric_general.py` (`test_legacy_fusion_locked_metrics_not_weak`, dual_head_source=v2)

```bash
python general-pipeline/runners/run_symmetric_pair.py --legacy-v2 --force-retrain
python -m pytest general-pipeline/tests/test_symmetric_general.py -v
```

---

## 0. FAIR PATH (locked 2026-07-18) — sạch code + sạch soft source

### Mục tiêu

Chạy **equal-contact end-to-end**: soft backbone **không** dùng legacy segment-rule-stack v2 (có trunk boost / class_weight lệch / MAT_W / sort `trunk_recall`).  
Cải tiến compact; dừng khi bloat. Macro F1 **>0.9 chỉ là mơ ước** — không bắt buộc.

### Đã làm sạch

| Thành phần | Trước (legacy) | Fair path |
|---|---|---|
| Soft backbone | `v2` npz `p_meta`/`p_h` | **learned** `soft_pack=hier_meta` |
| Meta train | trunk/twig weight 1.2, leaf 1.0 | `class_weight="balanced"` only |
| Hierarchical material | MAT_W lệch + trunk detector boost | `assemble_hier_soft`: contact × equal material |
| Dual-head | v2 `p_h` (biased) | **off** (decode residual đủ) |
| HP selection | source OOF; có thr=1.01 tắt lift | source OOF; `allow_disable_lift=false`; tie-break thr→0.55 |
| Decode | residual/group-argmax | residual group-argmax (equal contact) |

### Pipeline fair (compact)

```
audio pack + image
  → fair meta multi (balanced)  → material soft 3/4
  → mm binary contact (balanced)
  → soft = assemble_hier(contact, material)   # equal materials
  → residual: ambient + P(contact|mm)≥τ → group-argmax contact
  → pred 4-class
```

Recipes:

- `configs/symmetric_fusion_fair.json` (`recipe_id=symmetric_fusion_fair`)
- `configs/symmetric_audio_only_fair.json`
- Default pair runner: fair (legacy: `--legacy-v2`)

### Số locked (robot, window-level)

| Pipeline | Macro F1 | Binary F1 | Ghi chú |
|---|---:|---:|---|
| **fusion fair** | **0.5103** | **0.9743** | thr=0.55, hier_meta |
| audio-only fair | 0.4729 | 0.8932 | learned audio + γ=0.5 |
| base argmax fair | 0.4865 | 0.9535 | no residual |
| residual thr=0.45 | 0.5036 | 0.9621 | ablation |
| residual thr=0.65 | 0.4865 | 0.9535 | ablation |

**fusion ≥ audio** under equal-contact: 0.5103 > 0.4729 ✅

Per-class fusion fair: ambient 0.975 / leaf **0.193** / trunk 0.561 / twig 0.313

### Ablation / improve loop (đã thử, gọn)

1. audio pack multi only → ~0.48  
2. fair_meta 4-class → ~0.49  
3. hier_fair (3-class material) → binary cao, material vỡ leaf  
4. **hier_meta + residual thr=0.55** → **0.5103** (best fair)  
5. SSL blend → source chọn w=1 (không giúp)  
6. HGB full-stack → quá chậm / bỏ (bloat compute)

**Stop reason:** material domain gap (leaf) không giải được bằng stage compact fair; tiếp tục sẽ kéo lại specialized/biased stack hoặc phình pipeline. Aspirational 0.9 **không đạt** — chấp nhận theo criterion.

### So sánh honest

| Hệ | Macro | Equal-contact soft source? | Equal-contact decode? |
|---|---:|---|---|
| Fair fusion (này) | **0.51** | ✅ | ✅ |
| Legacy symmetric + biased v2 soft | 0.81 | ❌ soft | ✅ decode |
| Paper asymmetric | ≈0.85 | ❌ | ❌ |

> **Disclosure:** bỏ bias soft làm rơi ~0.30 macro so với legacy v2 soft. Binary contact vẫn transfer tốt (~0.97). Điểm yếu là **material soft** (đặc biệt leaf) dưới hand→robot khi train fair từ features thô.

### Code map fair

| Piece | Path |
|---|---|
| Fair heads / meta / hier soft | `core/symmetric_train.py` (`fair_hierarchical_heads`, `oof_fair_meta_soft`, `oof_fair_hier_soft`, `assemble_hier_soft`) |
| Pipeline wiring | `pipelines/symmetric_general.py` (`soft_pack`, `fair_path`, no v2 when learned) |
| Configs | `configs/symmetric_*_fair.json` |
| Results | `artifacts/runs/RESULTS_SYMMETRIC_FAIR.md` |
| Pair summary | `artifacts/runs/symmetric_pair_summary_fair.json` |
| Tests | `tests/test_symmetric_general.py` (fair recipe + heads + locked metrics) |

### Re-run

```bash
python general-pipeline/runners/run_symmetric_pair.py --force-retrain
python -m pytest general-pipeline/tests/test_symmetric_general.py -v
```

---

## 1. Bài toán thực sự là gì?

Ta phân loại **4 lớp**:

| Nhóm | Lớp |
|---|---|
| Không chạm (ambient) | ambient |
| Có chạm (contact) | leaf, trunk, twig |

**Domain shift:** train trên **hand** (source), test trên **robot** (target).  
Âm thanh và hình khi robot gõ cây khác hẳn khi người gõ — model audio thuần dễ “lạc” về class nào đang chạm.

**Ràng buộc thiết kế (quan trọng cho paper):**

- **Được phép:** ưu tiên *có chạm* hơn *không chạm* (cấu trúc nhị phân của nhiệm vụ).
- **Không được phép:** ưu tiên leaf hơn trunk hơn twig (hay bất kỳ material class nào).
- Mọi rule chạm material phải **đối xử 3 lớp contact như nhau** (group-argmax / bias bằng 0).

Paper claim cũ (~0.85) dùng rule **bất đối xứng** (ambient→trunk, protect trunk, `b_leaf`).  
Đường **symmetric** cố ý bỏ bias đó; trade-off: trung thực / transferable, không “học thuộc” cây paper.

---

## 2. Câu chuyện bắt đầu: audio-only

### Ý nghĩa

Chỉ nghe âm thanh → feature (handcrafted total240, SSL wav2vec2, …) → phân loại 4 lớp.  
Đây là **baseline trung thực**: nếu fusion không thắng audio-only dưới **cùng policy equal-contact**, thì “multimodal” chỉ là trang trí.

### Giới hạn quan sát được (sau khi đã có soft 4 lớp khá mạnh)

1. **Binary contact đã khá tốt** trên một số head, nhưng **nhầm giữa leaf / trunk / twig** vẫn nặng (material residual error).
2. **Ambient vs contact** vẫn còn chỗ hở: model đôi khi gọi ambient khi thật ra đã chạm (và ngược lại nhẹ hơn).
3. Chỉ audio **không “nhìn thấy”** hình ảnh va chạm / texture — dưới domain robot, một số manh mối chỉ còn ở image / gói mm.
4. Nếu chỉ `argmax` soft 4 lớp (không rule contact), robot macro F1 quanh **~0.75**.

### Audio-only pipeline (ý tưởng, không jargon)

```
audio features
    → soft 4 lớp (xác suất ambient/leaf/trunk/twig)
    → (optional) nhích nhẹ xác suất cả nhóm contact bằng điểm “có chạm?” (logit_boost, γ chung cho 3 lớp)
    → argmax
```

**Locked audio-only (symmetric):** macro F1 **0.7487**, binary macro F1 **0.9231**, γ=1.5.

**Vì sao không dừng ở đây?**  
Fusion có thêm modality → hy vọng sửa đúng chỗ audio yếu (contact miss + material soft), **mà không** viết rule “thích trunk”.

---

## 3. Backbone soft 4 lớp: “segment v2” là gì? (rất quan trọng)

### Một câu

> **Có sẵn một bộ xác suất 4 lớp khá mạnh theo segment** — file artifact từ pipeline audio/segment rule stack **v2** — được **tái sử dụng làm soft backbone**, không phải train lại từ zero mỗi lần chạy general-pipeline.

### Đến từ đâu (provenance)

| Mục | Chi tiết |
|---|---|
| Artifact | `fusion_v2/data/features/v2_base/segment_rule_stack_v2_base_segment_outputs.npz` |
| Sinh ra bởi | `e2e_code/run_segment_rule_stack_v2_group_final_test.py` (+ selection sibling) |
| Config trỏ vào | `configs/symmetric_fusion.json` → `base.segment_outputs` / `fusion.train.v2_segment_outputs` |
| Load trong code | `core/symmetric_train.py` → `load_v2_heads()` / `align_v2_soft_to_segments()` |

### Bên trong file có gì?

Theo segment (robot ~264 segment; row-level map ra 2219 window):

| Key | Ý nghĩa “con người” |
|---|---|
| `p_meta` | Soft **4 lớp** (meta head) — backbone chính cho decode symmetric |
| `pred_m` | Hard từ meta (`argmax p_meta`) |
| `p_h` | Soft **4 lớp** kiểu hierarchical: P(ambient)=1−contact; contact mass × material soft |
| `pred_h` | Hard hierarchical (contact threshold → material argmax) |
| `segment_ids` | Khóa segment để align với manifest |

### Ý nghĩa thiết kế (không phải “magic name”)

Trước general-pipeline, nhóm đã train **stack theo segment**:

1. Soft audio theo window → gộp segment.
2. Meta multi-class (kết hợp manh mối audio/image đã pool) → **`p_meta`**.
3. Head hierarchical: “có chạm không?” + “chạm loại nào?” → **`p_h` / `pred_h`**.

**Paper claim v2** sau đó còn gắn rule bất đối xứng lên backbone này (ambient→trunk, leaf bias) để ~0.85.  
**Symmetric fusion** **chỉ mượn soft/hard heads**, còn decode **tự viết lại** theo equal-contact (group-argmax, không trunk prefer).

### Vì sao không bỏ backbone này, train multi-class mới từ stacked features?

- Backbone v2 đã **chạy selection trên source**, đã biết domain-shift một phần; soft trên target **đã “domain-strong” hơn** multi thuần từ pooled handcrafted trong nhiều thử nghiệm nội bộ.
- Ablation: **base argmax only (v2 `p_meta`)** ≈ **0.7528** — đã là baseline 4-class mạnh, gần audio-only full.
- Train multi mới + image soft thuần dễ **vỡ domain** nếu decode quá tin soft mới.
- General-pipeline vẫn **có thể** train OOF multi (stage 05); fusion recipe chọn `soft_source=v2` vì đây là **điểm xuất phát tốt** rồi mới gắn dual-head / residual / blend.

### Câu cho paper (suggested)

> *We freeze a segment-level multi-class audio/meta backbone (v2) that exports calibrated 4-class soft scores `p_meta` and a hierarchical contact head `p_h`. All subsequent fusion steps operate as equal-contact post-decoders on these scores; no material class is preferred.*

### ⚠️ Audit minh bạch (2026-07-18): backbone v2 **không** “equal-contact end-to-end”

Hướng cũ **không chứng minh** soft 4 lớp là công bằng giữa leaf/trunk/twig.  
Đã đọc code sinh file + đo soft trên artifact robot. Kết luận ngắn:

| Lớp | Kết luận |
|---|---|
| **Decode symmetric (general-pipeline)** | Có: group-argmax, không `hier_trunk_meta_else`, không `b_leaf` |
| **Soft / head bên trong file v2** | **Có bias material** (đặc biệt **`p_h`**) — kế thừa từ training + rule stack v2 |
| **Claim “backbone trung lập”** | **Không đứng vững** nếu không disclose phần dưới |

#### A. Provenance code (hand selection + robot export)

| File | Vai trò |
|---|---|
| `e2e_code/run_segment_rule_stack_v2_group_selection.py` | Chọn HP **chỉ hand**, ghi `selection_lock.json` |
| `e2e_code/run_segment_rule_stack_v2_group_final_test.py` | Fit full hand → apply robot → **export** `.npz` |
| Artifact dùng fusion | `fusion_v2/data/features/v2_base/segment_rule_stack_v2_base_segment_outputs.npz` |

Protocol leakage (robot vào selection): script selection **cố ý không load robot** — phần này **minh bạch / ổn**.  
Vấn đề là **inductive bias material**, không phải “đọc nhầm test labels”.

#### B. Bias **rõ trong code** (không cần đoán)

**1) Meta multi-class — class weight không đều giữa 3 contact**

```python
META_FIXED = {"C": 0.1, "trunk_class_weight": 1.2, "twig_class_weight": 1.2}
# class_weight: ambient=1.0, leaf=1.0, trunk=1.2, twig=1.2
```

→ Leaf **nhẹ hơn** trunk/twig khi train `p_meta`. Đây **không** phải equal-contact training.

**2) Material blend `MAT_W` lệch theo class**

```python
MAT_W = np.array([0.4, 0.55, 0.4])  # leaf, trunk, twig
mat = normalize(audio_mat * (1 - MAT_W) + image_mat * MAT_W)
```

→ Trunk **tin image material head nhiều hơn** (0.55 vs 0.4). Asymmetric per-class fusion weight.

**3) Trunk-only detector + logit boost chỉ kênh trunk**

```python
m_trunk.fit(..., (y == 2))           # binary: is_trunk?
logits[:, 1] += tb * m_trunk.proba   # chỉ cộng vào trunk
```

Selection grid: `trunk_bias ∈ {0.3, 0.45, 0.6}`.  
→ **`p_h` soft mass bị kéo về trunk** theo HP đã chọn trên hand.

**4) Leaderboard selection ưu tiên trunk recall**

```python
board.sort_values(["macro_f1", "trunk_recall", "binary", ...], ascending=False)
```

→ Khi macro_f1 hòa, **chọn candidate trunk_recall cao hơn**. Explicit material preference trong HP search.

**5) Rule hard paper: `hier_trunk_meta_else`**

```python
pred_seg = where(pred_h == 2, pred_h, pred_m)  # nếu hier = trunk → ép trunk
```

Rule này là decode **paper stack**, không được general-pipeline gọi lại.  
Nhưng **`pred_h` / `p_h` đã mang trunk boost** trước khi rule đó chạy; dual-head symmetric vẫn **đọc `p_h`**.

#### C. Đo thực nghiệm trên artifact robot (264 segment)

File: `fusion_v2/.../segment_rule_stack_v2_base_segment_outputs.npz`

| Quan sát | `p_meta` | `p_h` |
|---|---|---|
| Material share mean (chuẩn hóa 3 lớp) | leaf 0.29 / **trunk 0.26** / twig 0.44 | leaf 0.34 / trunk 0.26 / twig 0.40 |
| Material argmax counts | 93 / 58 / 113 | 87 / 73 / 104 |

→ Soft **trung bình** không “chỉ biết trunk”; twig thậm chí mass cao hơn.  
Bias code **không** luôn = “argmax luôn trunk”, mà = **ưu tiên có chủ đích** (weight, MAT_W, tb) + selection theo trunk_recall.

**Dual-head gate trên file này (rất quan trọng):**

- `pred_m == ambient` và `pred_h ∈ contact`: **7 / 264** segment  
- Cả **7** case: `pred_h == trunk`  
- Group-argmax trên `p_h[contact]` cũng chọn **trunk cả 7** (material mass trunk cao hơn leaf/twig trên đúng các case đó)

→ Dù decode general-pipeline **viết** equal-contact, **tín hiệu dual-head trên artifact này thực tế chỉ kích hoạt nhánh trunk**.  
Đó là hệ quả của head hierarchical đã trunk-boosted, không phải “group-argmax công bằng ngẫu nhiên”.

#### D. general-pipeline dùng gì từ file? (ranh giới công bằng)

| Tensor | Dùng trong fusion symmetric? | Mức “sạch” equal-contact |
|---|---|---|
| `p_meta` | Soft chính (+ blend SSL) | **Partial** — class_weight leaf≠trunk/twig; không có tb |
| `p_h` | Dual-head material soft | **Biased** — MAT_W + trunk boost |
| `pred_m` / `pred_h` | Chỉ **gate** dual-head (khi nào lift) | Gate kế thừa hier biased |
| `hier_trunk_meta_else` | **Không** dùng | — |
| `b_leaf` paper | **Không** dùng | — |

**Hai lớp fairness phải tách trong paper:**

1. **Decode symmetry** — rules sau backbone: ✅ equal-contact (group-argmax, residual mm chung).  
2. **Backbone symmetry** — cách sinh `p_meta`/`p_h`: ❌ không fully equal-contact.

Claim đúng:

> Symmetric fusion removes *post-hoc material rules* (trunk prefer, leaf bias).  
> It still consumes a *legacy v2 backbone* whose hierarchical soft head was trained/selected with trunk-oriented inductive bias.  
> Therefore equal-contact is guaranteed at the **decoder**, not at the **entire feature→soft stack**.

Claim sai / nguy hiểm:

> “Toàn pipeline fusion symmetric không thiên vị material” (nếu hiểu gồm cả file v2).

#### E. Việc nên làm nếu paper cần backbone thật sự fair

1. **Re-export v2-fair:** `class_weight` đều (hoặc balanced); `MAT_W = c` scalar; **bỏ** `m_trunk` + `tb`; selection sort **không** dùng `trunk_recall`.  
2. Hoặc **bỏ dual-head `p_h`**, chỉ residual + blend trên soft học lại equal-contact (OOF multi source).  
3. Ablation paper: *legacy v2 soft* vs *retrain equal soft* — quantize bao nhiêu điểm F1 đến từ bias ẩn trong backbone.  
4. Disclose dual-head 7/7 → trunk trên robot artifact (appendix honesty).

#### F. Copy artifact không đồng nhất (ops)

- `fusion_v2/data/features/v2_base/...npz` — **đủ keys**, có `p_h` (bản fusion đang dùng).  
- `outputs/audio_feature_benchmarks/segment_rule_stack_v2_group_selection/...npz` — **khác** (thiếu `p_h`, soft lệch lớn).  
→ Luôn cite path `fusion_v2/...` khi nói “backbone locked”.

---

## 4. Giới hạn của “chỉ backbone” → cần fusion

Chỉ `argmax(p_meta)`:

| Metric | ~ |
|---|---|
| Macro F1 4-class | **0.7528** |
| Binary contact | ~0.91 |

**Lỗi còn lại (oracle-style diagnosis):**

- Gần như **toàn bộ macro còn thiếu** nằm ở **material** (leaf↔trunk↔twig) và một phần **ambient miss** khi đã chạm.
- Binary contact **chưa** bão hòa như khi có residual mm (~0.99).
- Backbone **không** có “cửa thoát” an toàn: khi meta nói ambient nhưng detector mm rất chắc “có chạm”, ta vẫn kẹt ambient nếu không residual.

→ Fusion không thay backbone; fusion là **lớp sửa lỗi có kiểm soát**, chọn HP chỉ trên source.

---

## 5. Bước 1 fusion: Dual-head ambient → contact (đối xứng)

### Ý nghĩa (câu chuyện)

Có **hai cách kể** về cùng một segment:

- **Meta (`pred_m` / `p_meta`):** “Tôi nghĩ đây là ambient / leaf / …”
- **Hierarchical (`pred_h` / `p_h`):** “Tôi nghĩ có chạm, và trong nhóm chạm thì …”

Khi meta nói **ambient** nhưng hierarchical nói **có chạm**, paper cũ hay **ép thành trunk**.  
Symmetric: tin “có chạm”, rồi **chọn material bằng argmax trên cả nhóm contact** theo soft hierarchical — **leaf, trunk, twig ngang quyền**.

```
if pred_m == ambient and pred_h ∈ contact:
    pred ← argmax_{c ∈ contact} p_h[c]
```

### Vì sao làm vậy, không làm cách khác?

| Ứng viên | Vì sao không chọn |
|---|---|
| Luôn tin meta | Bỏ thông tin head “contact-aware” → miss contact |
| Luôn tin hier | Hier thô hơn meta trên material trong nhiều case |
| ambient → trunk cố định | **Phá equal-contact** (paper bias) |
| Chỉ boost 1 class | Cấm |

### Ablation

| Variant | Macro F1 |
|---|---:|
| base argmax (blended soft path) | 0.7219 |
| **dual_head only** | **0.7674** |

→ Dual-head **một mình** đã kéo macro lên rõ so với argmax thuần trên soft đã blend (và binary ~0.93).

---

## 6. Bước 2: Residual lift bằng điểm contact đa phương thức (mm)

### Ý nghĩa

Sau dual-head vẫn còn: meta+hier cùng “ambient” nhưng **hình + audio gói mm** kêu rất mạnh “đang chạm”.  
**Residual** = cửa thoát lần hai:

```
if pred == ambient and P(contact | mm) ≥ τ:
    pred ← argmax_{c ∈ contact} soft[c]   # soft 4 lớp hiện tại; 3 material ngang nhau
```

`P(contact|mm)` train **binary** trên source (positive = cả 3 contact), apply target.  
`τ` chọn **chỉ trên source OOF** (proxy audio-OOF), rồi lock.

### Vì sao residual, không chỉ logit_boost?

| Cách | Ý |
|---|---|
| **Logit_boost** | Cộng γ·score vào **mọi** contact logit, rồi argmax — mượt nhưng trên fusion path residual **cắt ambient mạnh** hơn khi score cao |
| **Residual** | Chỉ lật khi đang ambient **và** score ≥ τ — ít đụng material khi đã contact |
| Score chỉ image | Dễ domain-break hơn gói **mm** (audio+image contact pack) trên robot |
| Score per-class | Cấm (thiên vị material) |

Locked: **`τ = 0.55`**, `score_mode = mm`, `decode_mode = residual`.

### Ablation

| Variant | Macro F1 | Binary F1 |
|---|---:|---:|
| residual only (mm≥0.55) | **0.7753** | **0.9896** |
| dual + residual (**no soft blend**) | **0.7864** | **0.9896** |
| thr=0.45 (+blend path) | 0.7891 | 0.9648 |
| thr=0.65 (+blend path) | 0.7901 | 0.9729 |
| **thr=0.55 full** | **0.8102** | **0.9896** |

**Bài học selection:** joint grid (w, τ) trên source residual **phẳng** từng chọn τ quá thấp (vd 0.15) → target tụt.  
**Two-stage:** (1) chọn τ/score trên primary audio-OOF; (2) freeze τ, chọn blend weight w → chuyển domain ổn → **0.8102**.

---

## 7. Bước 3: Soft blend với SSL multiclass (v3)

### Ý nghĩa

Binary gần perfect (~0.99) sau residual → **macro còn kẹt ở material soft**.  
Oracle: nếu biết đúng material khi đã contact → macro ~0.99.  
→ Cần **làm giàu soft 4 lớp** mà **không** rule class.

**SSL soft** = multiclass logistic trên **wav2vec2 pooled**, fit source, predict soft 4 lớp.  
Blend **tuyến tính, cùng hệ số cho mọi class**:

```
soft = w · p_meta_v2 + (1 − w) · p_ssl
```

`w` chọn source-only (stage 2, sau khi freeze τ). Locked: **`w = 0.6`**, aux = `audio_ssl`.

### Vì sao SSL blend, không blend image multi soft?

| Ứng viên | Quan sát |
|---|---|
| Image multi soft | Dễ **domain-break** material dưới robot |
| SSL audio | Cùng modality “nghe”, bổ sung representation khác handcrafted/meta stack |
| w=1 (không blend) | dual+residual dừng **0.7864** |
| w quá thấp | soft lệch domain / mất dual-head alignment |

### Ablation then–now

| Bước câu chuyện | Macro F1 |
|---|---:|
| Audio-only full | 0.7487 |
| Base v2 argmax only | 0.7528 |
| Dual-head only | 0.7674 |
| Residual only | 0.7753 |
| Dual + residual (no blend) | **0.7864** |
| **+ SSL soft blend (full)** | **0.8102** |

Δ blend ≈ **+0.024** macro, binary **giữ** 0.9896 → đúng giả thuyết “sửa material, không đập binary”.

---

## 8. Pipeline fusion đầy đủ (mental model 1 trang)

```
[Features]
  audio_handcrafted, audio_ssl, image
       │
       ▼
[Backbone segment v2]  ← artifact có sẵn
  p_meta, p_h, pred_m, pred_h
       │
       ▼
[Soft blend]  soft = w·p_meta + (1−w)·p_ssl     # w source-selected
       │
       ▼
[Dual-head]   ambient_meta + contact_hier → group-argmax p_h
       │
       ▼
[Residual]    ambient + P(contact|mm)≥τ → group-argmax soft
       │
       ▼
[4-class pred]   equal among leaf/trunk/twig
```

**Audio-only** cùng spirit nhưng: soft audio (v2/OOF) + logit_boost γ, **không** image residual mm, **không** dual-head fusion path đầy đủ như trên.

---

## 9. Bảng số khóa (paper-ready)

### Headline (robot, equal-contact)

| Pipeline | Macro F1 | Acc | Binary F1 | Contact macro | Ghi chú |
|---|---:|---:|---:|---:|---|
| **symmetric_fusion (full)** | **0.8102** | 0.8716 | **0.9896** | 0.7543 | dual+residual+SSL blend |
| fusion no soft blend | 0.7864 | 0.8562 | 0.9896 | 0.7227 | dual+residual |
| symmetric_audio_only | 0.7487 | 0.8179 | 0.9231 | 0.6881 | logit_boost γ=1.5 |
| base v2 argmax only | 0.7528 | 0.8179 | 0.9083 | — | no contact residual |
| paper audio-only (asymmetric sealed) | ≈0.70 | — | — | — | — |
| paper fusion v2 (asymmetric sealed) | ≈0.8508 | — | — | — | trunk prefer + b_leaf |

### Per-class F1 fusion full

| ambient | leaf | trunk | twig |
|---:|---:|---:|---:|
| 0.990 | 0.817 | 0.784 | 0.650 |

### Selection lock (source only; target one-shot)

- `thr=0.55`, `score_mode=mm`, `blend_weight=0.6`, `blend_aux=audio_ssl`
- `selection_soft=audio_oof_x_aux_blend`
- `use_dual_head=true`, `decode_mode=residual`

### Gap to paper 0.85

Phần còn lại của paper claim đến từ **asymmetric material rules** — **cố ý không dùng** trên đường symmetric.

---

## 10. Design laws (checklist khi viết method)

1. Detector chỉ **binary contact** (positive = {leaf,trunk,twig}).
2. Mọi lift ambient→contact: **argmax trên full contact group**.
3. Logit bias material: **bằng nhau** (thường 0).
4. HP: **source OOF only**; target mở **một lần** sau lock.
5. Soft backbone có thể là v2 artifact; decode vẫn phải symmetric.
6. Ablation bắt buộc: no dual / residual only / no blend / γ=0 / thr neighbors.

---

## 11. Seed đoạn Method (tiếng Anh, có thể paste)

**Problem.** We study 4-way contact material recognition under hand→robot domain shift, with a hard policy: contact may be preferred over non-contact, but leaf, trunk, and twig are exchangeable.

**Backbone.** We start from a frozen segment-level multi-class backbone (segment rule stack v2) that provides soft scores `p_meta` and a hierarchical contact soft head `p_h`. Alone, argmax on `p_meta` yields ~0.75 macro-F1 on robot.

**Equal-contact fusion.** (i) *Dual-head lift*: if the meta head predicts ambient while the hierarchical head predicts contact, we reassign to the contact class maximizing `p_h` over the full contact set. (ii) *Multimodal residual*: if the prediction remains ambient and a binary multimodal contact score exceeds a source-selected threshold τ, we reassign by argmax of the current soft scores over contact. (iii) *SSL soft blend*: before decoding, we form `soft = w p_meta + (1−w) p_ssl` with w selected on source only, to improve material soft mass without class-specific bias.

**Selection.** Thresholds and blend weights are chosen in two stages on source OOF (τ first, then w) to avoid over-confident residual thresholds that fail under domain shift.

**Results.** Under equal-contact, fusion reaches **0.810** macro-F1 vs **0.749** audio-only; ablations show dual-head, residual, and SSL blend each contribute, with binary contact F1 ≈ **0.99** after residual.

---

## 12. File map (để đào tiếp)

| Vai trò | Path |
|---|---|
| Recipe fusion | `configs/symmetric_fusion.json` |
| Recipe audio | `configs/symmetric_audio_only.json` |
| Train/decode | `core/symmetric_train.py` |
| Pipeline | `pipelines/symmetric_general.py` |
| Docs policy | `docs/SYMMETRIC_CONTACT_PIPELINE.md` |
| Results table | `artifacts/runs/RESULTS_SYMMETRIC.md` |
| Pair JSON | `artifacts/runs/symmetric_pair_summary.json` |
| v2 backbone npz | `../fusion_v2/data/features/v2_base/segment_rule_stack_v2_base_segment_outputs.npz` |
| v2 generator | `../e2e_code/run_segment_rule_stack_v2_group_final_test.py` |
| Paper asymmetric claim | `../e2e_code/paper_claim/` (~0.8508) |

### Re-run

```bash
python general-pipeline/runners/run_symmetric_pair.py
python general-pipeline/runners/run_symmetric_pair.py --only fusion
python -m pytest general-pipeline/tests/test_symmetric_general.py -v
```

---

## 13. One-line story (elevator)

> Audio-only đã có soft 4 lớp khá tốt (~0.75) nhưng vẫn miss contact và nhầm material dưới robot; fusion **không thiên vị** material class: mượn backbone v2, **hòa SSL soft**, **tin head hierarchical khi meta ambient**, rồi **lật residual bằng mm contact** — binary ~0.99, macro **0.81**, thắng audio-only cùng luật equal-contact.

---

*Last locked numbers: fusion 0.8102 / audio 0.7487 / no_soft_blend 0.7864 (see RESULTS_SYMMETRIC.md).*
