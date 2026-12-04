# Legal Language Models from Scratch for Indian Law

An end-to-end legal LLM project. I trained my own **32k BPE tokenizer** and **seven language-model architectures from scratch** on Indian legal text: Transformers, an FFT-based SSM, RetNet, Mamba-2, and hybrid retention + GQA models with mixture-of-experts. I then adapted them to **six downstream legal tasks** from the IL-TUR benchmark: NER, rhetorical roles, judgment prediction, statute identification, summarization and prior-case retrieval. No pretrained weights or outside text were used.

Every experiment is a Kaggle notebook with its outputs kept, so all logs, scores and plots can be seen without re-running anything.

**Highlights**
- **Best backbone:** a 254M-parameter hybrid retention + GQA + MoE model (113M active per token, validation perplexity 5.40).
- **Fine-tuning methods compared:** LoRA, LoRMA, AdaLoRA, rsLoRA, QLoRA, IA³, Houlsby/Pfeiffer/bottleneck adapters, gradual unfreezing, full fine-tuning and knowledge distillation.
- **63 leaderboard submissions** across 7 phases, with the best ranks being **17th** (judgment prediction) and **24th** (summarization).

---

## Final results

| Phase | Task | Metric | Best system | Test score | Rank |
|:-:|---|---|---|:-:|:-:|
| 1 | Legal LM pretraining | BERTScore-F1 | Arch 7: hybrid retention + GQA + MoE | **0.8349** | 34 |
| 2 | Legal named entity recognition | Strict macro-F1 | Ensemble of 4 Arch 7 taggers (LoRMA + LoRA) | **0.5418** | 56 |
| 3 | Rhetorical role prediction | Macro-F1 | Arch 7 + Arch 6 teachers → Arch 1 student (KD) | **0.5005** | 64 |
| 4 | Court judgment prediction | Macro-F1 | Full Arch 7, gradual unfreezing + soft labels | **0.8082** | 17 |
| 5 | Legal statute identification | Macro-F1 | Graph-augmented stacked ensemble of 7 models | **0.4006** | 34 |
| 6 | Abstractive summarization | BERTScore-F1 | Arch 7 + LoRMA with DANCER chunking | **0.8500** | 24 |
| 7 | Prior case retrieval | Micro-F1@7 | Bi-encoder + BM25 fusion, Arch 7 cross-encoder re-rank | **0.3833** | 44 |

Test scores and ranks come from the hidden-test leaderboards on Codabench, recorded on 7 November 2026. In total I made **63 leaderboard submissions** (listed [below](#all-63-leaderboard-submissions)).

---

## Repository structure

```
├── README.md
├── .gitignore
├── tokenizer/                        1 notebook   – 32k byte-level BPE + token files
├── phase1_pretraining/               7 notebooks  – Arch 1 … Arch 7
├── phase2_ner/                       7 notebooks
├── phase3_rhetorical_roles/          5 notebooks
├── phase4_judgment_prediction/       6 notebooks
├── phase5_statute_identification/    8 notebooks
├── phase6_summarization/             7 notebooks  (Exp 4 = 4a teacher generation + 4b student)
└── phase7_case_retrieval/            8 notebooks
```

- Each phase has one notebook per experiment, 49 notebooks in total. The best notebook in each phase ends in **`_BEST`**.
- Every notebook starts with a short overview and a list of its steps.
- Each main cell has a short heading that says what it does.

---

## Tokenizer

[`tokenizer/final_tokenization.ipynb`](tokenizer/final_tokenization.ipynb)

- **Tokenizer type:** byte-level BPE with a 32,000-token vocabulary, trained from scratch with Hugging Face `tokenizers`. It uses NFC normalisation, splits digits individually and has two special tokens, `<|endoftext|>` and `<pad>`.
- **Training sample:** taken proportionally from the four Phase 1 training files (Acts, High Courts, Supreme Court, Tribunals).
- **One recipe, three sample sizes:** I kept the same recipe throughout and retrained it on larger samples as the project grew.
  - Arch 1–3 used the first version (75M-token sample).
  - Arch 4 used the 200M-token version.
  - Arch 5–7 used the final version, which produces a 500M-token training file and a 5M-token validation file (uint16).
- **No outside resources:** no pretrained tokenizer or external text was used.

---

## Phase 1: Pretraining (7 architectures)

All models were built and trained from scratch in PyTorch on Kaggle (2 × T4).

| # | Notebook | Architecture | Params | Context | Training tokens | BERTScore-F1 |
|:-:|---|---|:-:|:-:|:-:|:-:|
| 1 | `arch1_decoder_transformer` | Decoder-only Transformer (8 layers, d = 576) | 51.5M | 2,048 | 75M × 2 epochs | 0.8209 |
| 2 | `arch2_encoder_decoder` | Encoder–decoder Transformer | 63.2M | 2,048 | 75M | 0.8134 |
| 3 | `arch3_fft_ssm` | FFT-based diagonal state-space model (12 layers) | 78.5M | 2,048 | 75M | 0.7912 |
| 4 | `arch4_retnet` | RetNet-style multi-scale retention (14 layers) | 78.8M | 2,048 | 200M | 0.8279 |
| 5 | `arch5_mamba2_ssm` | Mamba-2 style selective SSM (16 layers) | 80.6M | 2,048 | 120M | 0.8259 |
| 6 | `arch6_hybrid_retention_gqa` | 9 retention + 3 GQA layers, dense SwiGLU FFN | 112.5M | 1,024 | 500M | 0.8291 |
| 7 | **`arch7_hybrid_moe_BEST`** | Arch 6 + mixture-of-experts FFN | 254.2M (112.6M active) | 1,024 | 412M | **0.8349** |

**Arch 7 (final backbone)**

| Component | Setting |
|---|---|
| Layers / width | 12 blocks, d = 768 |
| Mixers | 9 multi-scale retention layers + 3 grouped-query attention layers (blocks 4, 8, 12) |
| Heads | 12 × 64; GQA uses 4 KV heads |
| FFN | 1 shared expert (1,024) + top-2 of 12 routed experts (512) |
| Position / norm / activation | RoPE / pre-norm RMSNorm / SwiGLU |
| Parameters | 254.15M total, 112.59M active per token |
| Auxiliary losses | load balance 0.01, router z-loss 1e-3 |
| Result | validation perplexity 5.40; decoding chosen on validation (T = 0.5, top-p 0.9, repetition penalty 1.1, 4-gram blocking) |

Every later phase fine-tunes these Phase 1 checkpoints. No pretrained weights from outside were used.

---

## Phase 2: Legal NER

The task is posed as BIO token classification, with spans rebuilt from character offsets. The model reads 1,024-token windows (stride 768), and a word-level span decoder turns the tags into spans.

| Notebook | Method | Test score |
|---|---|:-:|
| `exp1_lorma_arch7` | LoRMA on Arch 7 + BiLSTM head (also Exp 1b bidirectional and 1c variants) | 0.5244 |
| `exp1d_lorma_arch7_case_header` | Exp 1 + case header in every window | 0.5201 |
| `exp2_fullft_arch6` | Full fine-tuning of Arch 6 (without / with case header) | 0.4153 / 0.4765 |
| `exp3_lora_arch5` | LoRA on Arch 5 | 0.5023 |
| `exp4_kd_arch7_to_arch4` | Distillation Arch 7 → Arch 4 (no-KD baseline 0.4573) | 0.4910 |
| **`exp5_lora_lorma_ensemble_arch7_BEST`** | LoRA on Arch 7 + LoRMA/LoRA ensembles (63 and 70 docs) | **0.5418** |
| `exp6_pfeiffer_adapter_arch7` | Pfeiffer adapter on Arch 7 + 3-model ensemble | 0.5088 / 0.5372 |

## Phase 3: Rhetorical role prediction

Each sentence goes through a sentence encoder, then a BiGRU reads neighbouring sentences (up to 64 sentences of document context) before the 13-way classifier.

| Notebook | Method | Test score |
|---|---|:-:|
| `exp1_lorma_arch7` | LoRMA on Arch 7, 32 / 64-sentence context | 0.4201 / 0.4541 |
| `exp2_rslora_arch6` | rsLoRA (rank 64) on Arch 6 | 0.4559 |
| `exp3_ia3_arch4` | IA³ on Arch 4 | 0.4205 |
| **`exp4_kd_ensemble_to_arch1_BEST`** | Arch 7 + Arch 6 teachers → Arch 1 student (+ no-context ablation, ensembles, KD variants) | **0.5005** |
| `exp5_adalora_arch7` | AdaLoRA on Arch 7 (rank budget 12 → 4) | 0.4167 |

## Phase 4: Court judgment prediction

Binary decision prediction. The model reads the last 512-token chunks of each judgment and pools over the chunks to make the prediction.

| Notebook | Method | Test score |
|---|---|:-:|
| `exp1_lorma_arch7` | LoRMA on Arch 7, attention pooling | 0.7581 |
| `exp2_gradual_unfreezing_arch6` | Gradual unfreezing + layer-wise LR on Arch 6 | 0.7725 |
| `exp3_adapters_arch4` | Bottleneck adapters on Arch 4 (+ section ablation) | 0.7376 |
| `exp4_kd_arch1_student` | Arch 7 + Arch 6 teachers → Arch 1 student | 0.7732 |
| **`exp5_full_arch7_gradual_unfreezing_BEST`** | Full Arch 7, gradual unfreezing, LLRD, soft labels, last 8 × 512 tokens | **0.8082** |
| `exp6_full_ft_arch7_1024_chunks` | Full fine-tuning from step 0 with 1,024-token chunks | 0.7923 |

## Phase 5: Legal statute identification

Multi-label prediction over 100 statutes, with a threshold tuned for each statute.

| Notebook | Method | Test score |
|---|---|:-:|
| `exp1_lorma_arch7` | LoRMA on Arch 7, label-wise attention head | 0.3594 |
| `exp2_gradual_unfreezing_arch6` | Gradual unfreezing on Arch 6, hierarchical head, ASL, co-occurrence layer | 0.3680 |
| `exp3_adapters_arch4` | Bottleneck adapters on Arch 4, chunk MIL, class-balanced focal loss | 0.3663 |
| `exp4_kd_arch1_student` | Arch 6 + Arch 4 teachers → Arch 1 student | 0.3825 |
| `exp5_adalora_arch7` | AdaLoRA on Arch 7 with evidence-selected chunks | 0.3786 |
| `exp6_full_ft_arch7` | Full fine-tuning of Arch 7 (embeddings and routers frozen) | 0.3900 |
| `exp7_kd_v2_arch1_student` | Exp 6 Arch 7 + Arch 4 teachers → Arch 1 student | 0.3834 |
| **`exp8_graph_stacked_ensemble_BEST`** | Platt calibration + cross-fitted stacking + statute co-occurrence features over Exp 1–7 (CPU only) | **0.4006** |

## Phase 6: Abstractive summarization

Documents are split into chunks of about 676 tokens. Each summary sentence is matched to the chunk it comes from (DANCER), the model summarizes each chunk, and the chunk summaries are joined in order.

| Notebook | Method | Test score |
|---|---|:-:|
| **`exp1_lorma_arch7_BEST`** | LoRMA on Arch 7 | **0.8500** |
| `exp2_adalora_arch6` | AdaLoRA on Arch 6 with salient-sentence selection | 0.8387 |
| `exp3_houlsby_adapters_arch4` | Houlsby adapters on Arch 4, overlapping chunks | 0.8287 |
| `exp4a_teacher_generation_arch7` | Exp 1 model generates teacher summaries | – |
| `exp4b_kd_arch1_student` | Sequence-level KD into Arch 1 | 0.8469 |
| `exp5_full_ft_arch7` | Full fine-tuning of Arch 7 (routers frozen) | 0.8483 |
| `exp6_lora_case_context_arch7` | LoRA on Arch 7 + 96-token case header per chunk | 0.8493 |

## Phase 7: Prior case retrieval

The first stage is a bi-encoder (mean-chunk cosine plus chunk MaxSim) trained with InfoNCE on BM25 and ANCE-style hard negatives, and fused with BM25. The second stage is an Arch 7 cross-encoder that re-ranks the top 20 candidates and returns exactly 7 cases per query.

| Notebook | Method | Test score |
|---|---|:-:|
| `exp1_lorma_arch7` | LoRMA bi-encoder on Arch 7 + BM25 fusion | 0.3574 |
| `exp2_gradual_unfreezing_arch6` | Gradual unfreezing on Arch 6, hierarchical encoder | 0.3385 |
| `exp3_ia3_arch4` | IA³ on Arch 4, chunk MaxSim, RankNet loss | 0.3514 |
| `exp4_kd_arch1_student` | Distillation Arch 7 → Arch 1 | 0.3414 |
| `exp5_full_ft_arch7` | Full fine-tuning of Arch 7, document + MaxSim scores | 0.3698 |
| `exp6_qlora_arch7` | QLoRA (4-bit NF4 base + LoRA) on Arch 7 | 0.3745 |
| `exp7_cross_encoder_arch7` | Cross-encoder re-ranker (openings, top 6 blocks tuned) | 0.3698 |
| **`exp8_cross_encoder_aligned_arch7_BEST`** | Fully fine-tuned cross-encoder, openings + 2 TF-IDF-aligned passage pairs, β = 0.3 | **0.3833** |

---

## All 63 leaderboard submissions

A*k* = Phase 1 Architecture *k*. **Bold** = best in phase.

**Phase 1 (7)**
1. A1 decoder 0.8209
2. A2 encoder–decoder 0.8134
3. A3 FFT-SSM 0.7912
4. A4 RetNet 0.8279
5. A5 Mamba-2 0.8259
6. A6 hybrid 0.8291
7. **A7 hybrid-MoE 0.8349**

**Phase 2 (16)**
1. A7 LoRMA 0.5244
2. A6 full FT 0.4153
3. A6 full FT + header 0.4765
4. A7 LoRMA + header 0.5201
5. A5 LoRA 0.5023
6. A7 → A4 KD 0.4910
7. A4 no-KD 0.4573
8. A7 LoRA + LoRMA (new decoder) 0.5279
9. A7 LoRA + LoRMA v2 0.5372
10. A7 LoRA 0.5069
11. **A7 4-model ensemble 0.5418**
12. Ensemble on all 70 docs 0.5221
13. LoRMA on all 70 docs 0.5280
14. 3-model ensemble (adapter weight 0) 0.5372
15. A7 Pfeiffer adapter 0.5088
16. LoRMA + LoRA + adapter 0.5372

**Phase 3 (12)**
1. A7 LoRMA ctx32 0.4201
2. A7 LoRMA ctx64 0.4541
3. A6 rsLoRA 0.4559
4. A4 IA³ 0.4205
5. **A7 + A6 → A1 KD 0.5005**
6. KD without context 0.3762
7. 4-model mean ensemble 0.4898
8. Weighted ensemble 0.4921
9. KD round 2 0.4937
10. KD 16 epochs 0.4935
11. KD train + dev 0.4958
12. A7 AdaLoRA 0.4167

**Phase 4 (6)**
1. A7 LoRMA 0.7581
2. A6 gradual unfreezing 0.7725
3. A4 bottleneck adapters 0.7376
4. A6 + A7 → A1 KD 0.7732
5. **A7 full, gradual unfreezing + soft labels 0.8082**
6. A7 full FT with 1,024-token chunks 0.7923

**Phase 5 (8)**
1. A7 LoRMA 0.3594
2. A6 gradual unfreezing 0.3680
3. A4 adapters 0.3663
4. A6 + A4 → A1 KD 0.3825
5. A7 AdaLoRA 0.3786
6. A7 full FT 0.3900
7. A7 + A6 + A4 → A1 KD v2 0.3834
8. **Graph-augmented stack of Exp 1–7 0.4006**

**Phase 6 (6)**
1. **A7 LoRMA 0.8500**
2. A6 AdaLoRA 0.8387
3. A4 Houlsby 0.8287
4. A7 → A1 sequence KD 0.8469
5. A7 full FT 0.8483
6. A7 LoRA + case header 0.8493

**Phase 7 (8)**
1. A7 LoRMA 0.3574
2. A6 gradual unfreezing 0.3385
3. A4 IA³ 0.3514
4. A7 → A1 KD 0.3414
5. A7 full FT 0.3698
6. A7 QLoRA 0.3745
7. A7 cross-encoder (top 6 blocks) 0.3698
8. **A7 cross-encoder + aligned passages 0.3833**

---

## How to run

1. **Platform:** all notebooks were run on Kaggle with 2 × T4 (16 GB) GPUs. A few early Phase 1 prototypes also ran on a local RTX 3050.
2. **Data:** the Indian legal pretraining corpus (Acts, High Courts, Supreme Court, Tribunals) and the IL-TUR-based task splits, read from the Hugging Face dataset [`Exploration-Lab/CS-781-Capstone`](https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone). Access to it may be restricted. No other data was used.
3. **Secrets:** add your Hugging Face token as a Kaggle secret named `HF`. The notebooks read it with `UserSecretsClient`.
4. **Inputs:**
   - **Phase 1:** attach the tokenizer and token files.
   - **Phases 2–7:** attach the Phase 1 checkpoint of the backbone the notebook uses (Arch 1, 4, 5, 6 or 7).
   - **Distillation and ensemble notebooks:** also attach the outputs of the experiments they build on (teacher probabilities, saved embeddings or score files).
5. **Run All:** each notebook stays under Kaggle's 12-hour limit and saves resumable checkpoints. It ends by writing `prediction.json` and `submission.zip` for the test leaderboard.

**Libraries:** PyTorch, Hugging Face `tokenizers` / `transformers` / `huggingface_hub`, NumPy, scikit-learn, matplotlib, `bert-score`, and `bitsandbytes` (QLoRA only).

---

## Model weights and large files

Model checkpoints, token files, saved probabilities and submission ZIPs are **not** stored in this repository because of GitHub's file-size limits (see [`.gitignore`](.gitignore)). They are kept in my Hugging Face and Kaggle storage and are attached as notebook inputs when running.

---

## References

- Joshi et al., *IL-TUR: Benchmark for Indian Legal Text Understanding and Reasoning*, ACL 2024.
- Bihany, Patel and Modi, *LoRMA: Low-Rank Multiplicative Adaptation for LLMs*, Findings of ACL 2025.
- Sun et al., *Retentive Network*, 2023 · Dao and Gu, *Mamba-2 / SSD*, ICML 2024 · Ainslie et al., *GQA*, EMNLP 2023.
- Hu et al., *LoRA*, ICLR 2022 · Zhang et al., *AdaLoRA*, ICLR 2023 · Dettmers et al., *QLoRA*, NeurIPS 2023 · Liu et al., *IA³*, NeurIPS 2022.
- Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015 · Gidiotis and Tsoumakas, *DANCER*, 2020 · Khattab and Zaharia, *ColBERT*, SIGIR 2020.

