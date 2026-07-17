| Thành phần        | Thiết lập                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------ |
| Train             | 80% dữ liệu hand-held (paper ≈5840 nếu pool ≈7300; **public set lớn hơn** — dùng segment-level 80%)   |
| Validation        | 20% dữ liệu hand-held (paper ≈1460 nếu pool ≈7300; **public set lớn hơn**)                            |
| Test              | Toàn bộ dữ liệu robot (paper ≈1200; public ≈2218 complete), **không dùng trong train**, **zero-shot** |
| Split unit        | **Segment** (`prefix + segment_id`), stratified theo class — tránh leakage window/frame               |
| Optimizer         | AdamW                                                                                                  |
| Loss              | CrossEntropy                                                                                           |
| Epoch             | 50                                                                                                     |
| Batch size        | 4                                                                                                      |
| Num workers       | 2 (paper)                                                                                              |
| Audio window      | 0.8 s (paper ablation peak; có chỗ viết “1 second” khi mô tả sample)                                 |
| Audio SR          | 16 kHz                                                                                                 |
| Mel Spectrogram   | 128 × 1024 (AST path)                                                                                  |
| Image size        | 224 × 224                                                                                              |
| Backbone          | AST + CLAP (HTSAT / LAION-Audio-630K) + ViT-B/16 (pretrained, **freeze**)                              |
| Embeddings        | AST 768 + CLAP 512 + ViT 768 → fusion transformer → MLP                                                |
| Trainable modules | Transformer fusion + MLP classifier                                                                    |
| Metrics           | Multiclass P/R/F1 + binary ambient-vs-contact P/R/F1                                                   |

## Ghi chú đối chiếu paper (đã validate)

| Mục | Ghi chú |
| --- | --- |
| Số sample | Sec. IV-C: pool train ≈7300, eval ≈1200. Sec. V: “trained on ≈3500”. Summary 5840/1460 = 80/20 của 7300. Public release local: probe 10676, robot 2218 complete. |
| F1 target | Abstract/Fig.8: multiclass **0.82**, binary **0.94**. Table I/II multimodal pretrained: **0.74** / **0.90**. Paper **tự mâu thuẫn** — báo cáo cả hai mốc khi compare. |
| Thiếu trong paper | Learning rate, số layer/head fusion transformer, seed split — notebook ghi rõ assumption trong `config.json`. |
| Preprocess | Spectral gating + pitch/noise/motor-noise aug (paper); public set không kèm noise reference → notebook xấp xỉ pitch/noise. |
