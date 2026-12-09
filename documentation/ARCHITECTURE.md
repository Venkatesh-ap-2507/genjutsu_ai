# Custom Multimodal Facial-Intelligence Model: Architecture and Plan

Status as of 07/12/2026: **Phase 3 prototype complete.** A 5.5M-parameter decoder language model, built and trained by us from scratch on a laptop. It is a research prototype, not a frontier model. Frontier models are trained with roughly 10^25 FLOPs or more; our first run used about 7 x 10^14 (16.4M tokens x 44M FLOPs per token), about ten orders of magnitude less.

Contents:

1. Repository analysis
2. Hardware (measured)
3. Recommended architecture
4. LLM core (implemented)
5. Vision encoder (Phase 4 design)
6. Multimodal integration (Phase 5 design)
7. Mathematical reasoning engine (Phase 6, engine implemented)
8. Facial and 2D-3D spatial intelligence (Phase 7 design)
9. Supervisory evaluation (Phase 8 design)
10. Training requirements
11. Compute estimates
12. Roadmap and milestones
13. Component provenance
14. Licence register

Decision records live in [decisions/](decisions/).

---

## 1. Repository analysis

The repository (`new/`) is not under git yet. It holds two Python packages that share one virtualenv (`../.venv`, Python 3.12).

| Package | What it is | Status |
|---|---|---|
| `src/genjutsu_swap/` | Working reference-based video face-swap application: detection, ArcFace embeddings, InSwapper, GFPGAN restoration, face tracking, rule-based orchestrator, ffmpeg output. 45 tests. | Working, but every model in it is **third-party and non-commercial** (insightface, InSwapper, GFPGAN). |
| `src/custom_frontier_model/` | This project: our own model code. | Phase 3 done (LLM core and training stack). |

The face-swap application is the Phase 11 integration target. Its orchestrator (`genjutsu_swap/orchestrator/`) already defines the interface our model will eventually drive: per-frame reports in, accept / retry / keep-original decisions out.

Layout decision: the requested `custom_frontier_model/` tree is adopted as a second package in the same repo, under `src/`, so both share tests, configs and the venv. Subpackages are created when their phase starts, never as empty placeholders.

```
src/custom_frontier_model/
  llm_core/          tokenizer, embeddings (RoPE), attention (GQA + KV cache), transformer   [Phase 3, done]
  training/          data, schedule, checkpoint, tracking, trainer                            [Phase 3, done]
  evaluation/        language-model evaluation (loss, perplexity, bits per byte)              [Phase 3, done]
  infra/             hardware inspection, compute and memory estimator                        [Phase 1, done]
  vision_encoder/    ViT, patch embeddings, image processing                                  [Phase 4]
  multimodal/        projector, fusion, alignment                                             [Phase 5]
  mathematical_engine/  vectors, matrices, transforms, rotations, projection, pose, mesh, MCP [Phase 6, engine done]
  inference/         OpenRouter tool loop (fallback when Claude Code is not used)              [Phase 6]
  facial_intelligence/  per-object 2D masks, landmarks, iris, brows, hair strands, mapper     [Phase 7, v0 done]
  spatial_intelligence/ head frame, 68-pt mesh, depth, curvature, head model, relations       [Phase 7, v0 done]
  supervisory_model/    per-frame checks and corrective guidance                              [Phase 8, v0 done]
  inference/            pipeline, orchestrator bridge to genjutsu_swap                        [Phase 11]
scripts/              inspect_hardware, estimate_compute, prepare_tinystories, train_lm, eval_lm, sample_lm
configs/llm/          tiny.yaml (trained), small.yaml (next)
tests/frontier/       22 unit tests
documentation/        this file, decisions/
experiments/          hardware.json, lm_eval_results.jsonl (commit these)
runs/, data/text/     checkpoints and token files (git-ignored)
```

## 2. Hardware (measured, `scripts/inspect_hardware.py`)

| Item | Value |
|---|---|
| Machine | Apple M5, 10 CPU cores, 8-core GPU, macOS 27.2 |
| Memory | 16 GB unified (CPU and GPU share it); PyTorch MPS budget 11.8 GiB |
| CUDA | None. No NVIDIA GPU. PyTorch uses Apple's MPS backend. |
| Storage | 460 GB disk, 249 GB free |
| PyTorch | 2.15.0. MPS works; bf16 / fp16 autocast, fused attention and `torch.compile` all work. |
| Peak matmul (4096^2) | 2.95 TFLOPS fp32, 12.4 TFLOPS bf16 |
| **Sustained training** | **about 83k tokens/s, about 3.7 TFLOPS** on the tiny model with `torch.compile` (30k tokens/s without), measured over 400 steps excluding validation time |

What this means:

- **Good for:** models up to about 100M parameters, small vision encoders (ViT-Tiny/Small at low resolution), all unit tests, data pipelines, evaluation, and LoRA fine-tuning of small (<1B) pretrained models.
- **Not suitable for:** pretraining anything above about 100M parameters in reasonable time, or full fine-tuning of 1B+ models (training state alone is 16 bytes per parameter, 12 GB at 0.8B).
- **Code is device-agnostic** (`pick_device`: cuda > mps > cpu), so the same scripts run on rented NVIDIA GPUs. Multi-GPU (DDP/FSDP) is planned for Phase 10 and not built yet.

## 3. Recommended architecture

One principle runs through the design: **the language model plans, explains and decides; specialised numerical modules compute; independent checks verify.** Language models are unreliable at exact arithmetic, and face geometry needs exact numbers. So the LLM never does pixel or vector maths in its weights. It calls tools and reads their results.

```
 image / video frame                       text instruction
        |                                          |
 [Vision encoder: ViT]  --patch tokens-->  [Projector]  --visual tokens-->  [LLM core: decoder transformer]
        |                                                                       |   ^
        | dense features                                     <|tool_call|> JSON  |   | <|tool_result|>
        v                                                                       v   |
 [Facial intelligence heads]   [Spatial heads]                     [Mathematical engine: exact numpy/torch]
  segmentation, landmarks,      depth, 3D mesh, pose,               vectors, matrices, transforms,
  per-part embeddings           camera projection                   projection, mesh geometry
        \___________________________|_____________________________________/
                                    v
                    [Supervisor: independent metrics + learned critic]
                     reprojection error, mesh validity, temporal jitter,
                     identity score, depth error -> pass / fix / reject + feedback
                                    v
                    [Application: genjutsu_swap orchestrator] -> video
```

Why this shape:

- **Shared vision backbone, separate task heads.** One encoder learns general visual features; small heads specialise (segmentation, landmarks, depth, mesh). Cheaper than separate models and the features help each other.
- **Projector, not deep fusion, first.** Connecting a vision encoder to an LLM through a learned projector (LLaVA style) is the simplest design that works and trains on a laptop. Cross-attention layers (Flamingo style) are the upgrade path. See section 6.
- **Tools for maths.** Exact, testable, cheap. The LLM learns *when* and *how* to call them. See section 7.
- **Supervisor outside the model.** Hard metrics first; a learned critic only on top of them, never instead of them. See section 9.

## 4. LLM core (implemented, Phase 3)

Code: `src/custom_frontier_model/llm_core/`. Decision record: [0003](decisions/0003-llm-architecture.md).

| Component | Choice | Why |
|---|---|---|
| Tokenizer | Byte-level BPE, our own trainer, 4096 tokens on TinyStories | No unknown tokens for any language; small vocab suits small models. 8 special tokens reserved for images, tool calls and JSON so ids stay stable. [0002](decisions/0002-tokenizer.md) |
| Positions | Rotary (RoPE), theta 10,000 | Relative positions, no parameters, extends to longer context better than learned absolute positions. |
| Attention | Causal, grouped-query (8 query heads share 4 KV heads), PyTorch fused SDPA, KV cache | GQA halves KV-cache memory with little quality loss. KV cache verified against full recompute in tests. |
| Feed-forward | SwiGLU, hidden = 8/3 x d_model | Better quality per FLOP than GELU MLPs at equal parameters. |
| Normalisation | RMSNorm, pre-norm | Pre-norm keeps deep stacks stable; RMSNorm matches LayerNorm quality at lower cost. |
| Output | Tied input/output embeddings, no biases | Saves parameters (important when the vocabulary is a large share of a small model). |
| Init | N(0, 0.02); residual projections scaled by 1/sqrt(2 x layers) | Keeps activations stable as depth grows (GPT-2). |
| Multimodal hook | `forward(inputs_embeds=...)` | Lets Phase 5 splice image tokens into the sequence without changing the LLM. |
| Structured output | Reserved `<|json|>`, `<|tool_call|>`, `<|tool_result|>` tokens | Phase 6 trains the model to emit JSON tool calls; a grammar-constrained decoder is planned. |

### Train from scratch, continue pretraining, or start small?

| Option | Verdict |
|---|---|
| Train from scratch at prototype scale | **Doing now.** Proves the stack end to end, every component understood and tested. Cannot reach useful language ability locally. |
| Continue pretraining / fine-tune an openly licensed base | **Recommended for capability (Phase 10).** Candidates with Apache-2.0 weights and published data: OLMo 2 (AI2), SmolLM2 (Hugging Face). Verify the licence at adoption time. Our code would load their weights into a matching config, or we distil from them. |
| Train a capable model from scratch | Needs rented GPUs: about 7 A100-days for 0.8B parameters (section 11), plus data engineering. Revisit after Phase 10 shows where our architecture beats the baseline. |

### First training run (real, 07/12/2026)

Config `configs/llm/tiny.yaml`: 6 layers, d_model 256, 8 heads / 4 KV heads, context 256, **5,475,584 parameters**. Data: TinyStories validation file re-split by story into our own train (20,891 stories, 4.55M tokens) and held-out val (1,099 stories, 243k tokens). 2000 steps x 8192 tokens = 16.4M tokens (about 3.6 passes), bf16 autocast, `torch.compile`, 4 min 12 s on the M5.

| Step | Train loss | Val loss | Val perplexity |
|---|---|---|---|
| 250 | 3.20 | 3.27 | 26.4 |
| 1000 | 2.40 | 2.47 | 11.8 |
| 2000 | 2.17 | 2.21 | 9.2 |

Held-out result (`scripts/eval_lm.py`, full val split, fp32): **loss 2.2145, perplexity 9.16, 0.804 bits per byte**. Train and val stayed close, so no overfitting yet; val was still falling at the end. Samples are grammatical, story-shaped English that loses track of characters and plot. That is the expected ceiling for this size and data, not a bug.

## 5. Vision encoder (Phase 4 design)

Goal: turn an image into (a) a grid of spatial patch tokens and (b) a pooled image embedding, both usable by the LLM and by dense facial heads.

- **Architecture:** Vision Transformer. Patch embedding by a strided convolution (patch 16 at 224 px; patch 8 at 112 px for face crops), 2D RoPE for patch positions (consistent with the LLM, handles variable resolution), pre-norm blocks reusing our RMSNorm/SwiGLU, 4 learned "register" tokens (reduces attention artefacts in dense features), no CLS token: mean-pool for the global embedding.
- **Sizes:** ViT-Tiny (5.7M params, d 192, 12 layers) for local work; ViT-Small (22M) when on rented GPUs.
- **Training objectives, in order:**
  1. Masked autoencoding (MAE): mask 75% of patches, reconstruct pixels. Self-supervised, needs no labels, so any licensed image set works.
  2. Image-text contrastive (SigLIP-style sigmoid loss) once a licensed captioned set is available. This is what aligns image features with language.
  3. Task heads (Phase 7) fine-tune on dense face labels.
- **Object identification:** a detection head (DETR-style set prediction, or simpler anchor-free heatmaps for the face-only first version).
- **Milestone:** linear-probe accuracy on a held-out classification set beats a random-init encoder by a clear margin; MAE reconstruction loss curve logged.

## 6. Multimodal integration (Phase 5 design)

- **Connector:** 2-layer MLP projector from vision width to LLM width (LLaVA). Image tokens are inserted between `<|image_start|>` and `<|image_end|>` through `inputs_embeds`, already supported by `DecoderLM`.
- **Token budget:** a 224 px image at patch 16 is 196 tokens. If context gets tight, add a Perceiver resampler (fixed 32-64 learned queries cross-attending to patches).
- **Upgrade path:** gated cross-attention layers interleaved in the LLM (Flamingo), which keep text-only ability intact while adding vision.
- **Training stages:** (1) freeze encoder and LLM, train only the projector on image-caption pairs (alignment); (2) unfreeze the LLM (or LoRA) for instruction data that mixes images, questions and tool calls.
- **Loss:** next-token cross-entropy on text tokens only (image positions masked with `ignore_index`).
- **Milestone:** captioning loss on held-out pairs beats a text-only baseline that sees no image (proves the image is used).

## 7. Mathematical reasoning engine (Phase 6, engine implemented)

**Implemented (07/12/2026, decision 0005).** Twelve exact tools in `mathematical_engine/tools.py`, each with a JSON schema: `vector_ops`, `matrix_ops`, `fit_similarity_transform` (Umeyama, with arcface_112 / arcface_128 / ffhq_512 templates), `transform_ops`, `rotation_convert` (matrix, euler, quaternion, axis-angle), `project_points`, `unproject_points`, `reprojection_error`, `estimate_head_pose` (SQPnP), `mesh_analyze`, `barycentric`, `landmark_metrics`. Each result includes its own checks and notes on any assumption it made. Served to large models two ways:

- **Claude Code (primary):** MCP stdio server `mathematical_engine/mcp_server.py`, registered in `Genjustic/.mcp.json` as `face-math`.
- **OpenRouter (fallback):** `inference/openrouter_agent.py`, run with `scripts/face_math_agent.py`.

Tested against known answers in `tests/frontier/test_fm_math_engine.py` (33 tests). The design below remains the plan for teaching our own LLM to call the same tools.


Split responsibilities:

- **Engine (exact code):** vectors (dot, norm, cosine), matrices (multiply, inverse, SVD, decompositions), 2D/3D similarity and rigid transforms (Umeyama, already in `genjutsu_swap/alignment`), pinhole and weak-perspective projection, barycentric coordinates, mesh operations (normals, areas, edge lengths, Laplacian), depth-map to point-cloud conversion. Pure numpy/torch, unit-tested against closed-form answers and property tests.
- **Protocol:** the LLM emits `<|tool_call|>{"op": "similarity_transform", "src": "landmarks_a", "dst": "template"}`, the runtime validates it against a JSON schema, runs it, and returns `<|tool_result|>{...}`. Large arrays are passed by reference (ids into a workspace), never as text.
- **LLM training:** synthetic, programmatically verified problems (we generate the question, the correct tool sequence and the answer), so data is unlimited and licence-free. Reward = executed result matches ground truth.
- **Verification:** every result is re-checked (for example, residual of a fitted transform, orthogonality of a rotation). The supervisor sees the checks.
- **Milestone:** tool-call validity above 99% and task accuracy measured on a held-out set of generated problems with unseen parameter ranges.

## 8. Facial and 2D-3D spatial intelligence (Phase 7, v0 implemented)

**v0 implemented (07/12/2026, decision 0006), built only from models already installed** (insightface buffalo_l
68 3D + 106 2D landmarks, SegFormer-B2 clothes for hair and face skin). The user chose no further downloads.
`FaceObjectMapper` turns each face into 32 separate objects, each with id, source, mask, contour, 2D landmarks,
3D head-frame coordinates (mm), depth, sub-mesh, normals, curvature, visibility and a numeric vector:

| Objects | Source | How |
|---|---|---|
| Eyes, upper/lower eyelids, eye regions, brows, nose, bridge, tip, nostrils, upper/lower lip, mouth opening and region, cheeks, jawline, chin/jaw | Measured (landmarks) | Polygons on the 68 layout; brow thickness measured from pixels |
| Iris, pupil | Estimated | Darkest region in the eye opening; radius from anthropometric ratio |
| Hair, forehead, hairline | Segmentation | SegFormer hair and face-skin labels; hairline = forehead/hair boundary; strand direction from the image structure tensor |
| Hair 3D | Estimated geometry | Separate two-layer shell on a skull ellipsoid; thickness measured from the hair silhouette beyond the skull |
| Ears, neck | Estimated | Anthropometric placement on the skull model (validated visually: the ear estimate lands on the real ear at 45 degree yaw) |

3D: head frame from the landmarks (pose-invariant, mm via 63 mm eye distance), fixed 117-triangle mesh
(`topology68.py`), dense face depth by rasterising the mesh, curvature by quadric fits, volumes relative to the
facial plane. 2D-3D: the landmark model's scaled-orthographic mapping both ways, plus a perspective PnP check.
Relations (section 5 of the brief) are computed by the maths engine (`relations.py`). Reference mapping
(`compare.py`): per-object Umeyama fit reference vs target. Supervision (`supervisory_model/checks.py`):
detection, landmark fit, mesh folds, depth ordering, relation ranges, segmentation agreement, hairline,
reprojection, temporal change; each failure names the module and the corrective action. Claude reviews the
overlay image through the `face_object_map` MCP tool.

Known limits of v0: 68 landmarks are sparse (cheek and forehead curvature are coarse); no learned depth, iris or
ear detector; hair of two touching people can merge into one mask (the supervisor flags these frames);
cross-frame tracking is per frame without smoothing. The trained heads below remain the plan.

### Phase 7 trained-model design

Components: eyes, eyebrows, nose, mouth, lips, cheeks, forehead, jawline, chin, ears, hair, neck, full head.

| Output | Head on the shared ViT | Loss | Independent metric |
|---|---|---|---|
| Part segmentation (one class per component) | Lightweight FPN decoder | Cross-entropy + Dice | mIoU per part |
| 2D landmarks (dense, our own point set) | Heatmap + offset regression | Adaptive wing / L1 | NME (normalised mean error), failure rate |
| Per-part embeddings | Masked average of patch features per part | Contrastive across views of the same person (consented data) | Retrieval accuracy |
| Head pose (yaw, pitch, roll) and camera | Regression of rotation (6D representation) + translation | Geodesic loss | Mean angular error |
| Depth | Dense regression | Scale-invariant log loss | AbsRel, RMSE on held-out depth |
| 3D mesh (our own template topology) | Per-vertex offsets from a template + pose | Landmark reprojection, photometric (differentiable rasteriser), mesh smoothness | Point-to-surface error vs scans, reprojection error |

Spatial relationships (for example "the nose tip is in front of the eye plane") are computed by the maths engine from the mesh, not guessed by the LLM.

**Data is the hardest part, legally.** Most public face datasets and 3D face models (for example CelebAMask-HQ, FFHQ, FLAME, Basel Face Model) are research-only or non-commercial. The recommended path for a product: an in-house, consent-based capture programme (signed consent, purpose limitation, retention policy) plus synthetic rendered faces we generate ourselves, with public research sets used only for internal benchmarking where their licences allow it. This needs legal review before Phase 7 data collection.

## 9. Supervisory evaluation (Phase 8 design)

The supervisor never relies only on a model judging itself.

| Check | Method (independent of the model being checked) |
|---|---|
| Geometric consistency | Reproject 3D landmarks with the predicted camera; error in pixels |
| Mesh validity | Self-intersections, flipped normals, edge-length outliers |
| Depth quality | Consistency between predicted depth and the mesh; AbsRel on labelled sets |
| Temporal stability | Landmark jitter and identity drift across frames |
| Identity | Cosine similarity with an embedding model *not* used in training (third-party ArcFace as an outside judge) |
| Maths outputs | Recompute with a second method; check invariants |
| Language / structure | JSON schema validation; tool-call success rate |

A learned critic (small transformer over these metrics plus image features) comes later, trained on labelled failures, to rank and explain problems. It outputs corrective feedback (which module, what failed, suggested retry) that the orchestrator acts on.

## 10. Training requirements

| Module | Objective | Data needed (licensed) |
|---|---|---|
| LLM | Next-token prediction, then instruction tuning | Text: TinyStories (done); then open-licensed corpora with documented provenance (for example Dolma or FineWeb subsets, licences to verify) |
| Vision encoder | MAE, then sigmoid contrastive | Licensed images; licensed image-caption pairs |
| Projector | Captioning loss | Image-caption pairs |
| Maths tool use | Verified synthetic problems | Generated by us |
| Facial / spatial heads | Segmentation, landmark, depth, mesh losses | Consented face captures + our own synthetic renders |
| Supervisor critic | Classification / ranking of failures | Labelled failure cases from our own runs |

Implemented training features (Phase 3): streaming data preparation (flat memory at any corpus size, held-out duplicates removed), memory-mapped token datasets, AdamW with weight decay on matrices only, linear warmup and cosine decay, gradient accumulation and clipping, bf16 autocast, `torch.compile`, fixed-window validation, atomic checkpoints, exact resume (verified bit-identical in tests), per-run config/environment/metrics files, checkpoint comparison with file hashes.

## 11. Compute estimates (`scripts/estimate_compute.py`)

FLOPs = 6 x params x tokens + attention term. Tokens = 20 x params (compute-optimal, Hoffmann et al. 2022); modern models often train far longer. Training state = 16 bytes per parameter (weights, gradients, AdamW moments), activations extra.

| Model | Params | Tokens | FLOPs | Train state | On this M5 (3.7 TFLOPS sustained, measured) | One A100-class GPU (150 TFLOPS sustained, assumed) |
|---|---|---|---|---|---|---|
| tiny (trained) | 5.5M | 0.11B | 4.1e15 | 0.08 GB | 0.3 h | minutes |
| small (`small.yaml` as configured) | 25.7M | 0.33B | 5.9e16 | 0.38 GB | 4.4 h | about 7 min |
| ~100M | 100M | 2.0B | 1.4e18 | 1.5 GB | about 4.5 days | about 3 h |
| ~0.8B | 808M | 16B | 9.1e19 | 12 GB | not practical (about 290 days, memory too tight) | about 7 GPU-days |
| ~6B | 5.8B | 116B | 4.8e21 | 86 GB | no | about 370 GPU-days (multi-node) |
| ~55B | 55B | 1.1T | 4.4e23 | 825 GB | no | about 34,000 GPU-days |

Other modules: ViT-Tiny MAE at 112 px on about 1M images for 100 epochs is roughly 2e17 FLOPs (about 15 h locally). Projector alignment is cheap (only the MLP trains). Multimodal instruction tuning of a 100M LLM fits locally; above 1B it needs rented GPUs and LoRA.

The local M5 is the right machine for Phases 3 to 8 at prototype scale. From Phase 10, budget for rented NVIDIA GPUs; the code already runs on CUDA, and distributed training (PyTorch DDP, then FSDP) is the next infrastructure item.

## 12. Roadmap and milestones

Every milestone has a measurable exit test. Nothing moves to "done" on a demo alone.

| Phase | Deliverable | Exit criteria | Status |
|---|---|---|---|
| 1 | Hardware and repo inspection | `experiments/hardware.json`, this document | Done |
| 2 | Architecture and decisions | This file + decision records | Done (living document) |
| 3 | LLM prototype | Tests pass; real run with held-out loss falling; resume exact; eval reproducible | **Done**: 0.804 bits/byte on held-out TinyStories |
| 3b | `small.yaml` on full TinyStories train set (2 GB, `prepare_tinystories.py --variant full`) | Beats tiny on the same 1,099 held-out stories, in bits per byte | Next (data prep ready) |
| 4 | ViT encoder + MAE pretraining | Linear probe beats random init; dense features usable by a landmark probe | Planned |
| 5 | Projector + captioning | Held-out caption loss beats a blind (no-image) baseline | Planned |
| 6 | Maths engine + tool-calling LLM | >99% valid tool calls; accuracy on unseen-parameter problems | Engine done and served over MCP / OpenRouter; our own LLM's tool calling planned |
| 7 | Facial and spatial heads | mIoU, NME, depth AbsRel, mesh reprojection error vs third-party baselines on the same split | v0 object mapper done from installed models; trained heads planned, consented data needed |
| 8 | Supervisor | Catches injected faults (known-bad meshes, jittery tracks) with measured precision/recall | Planned |
| 9 | Dataset and pipeline hardening | Dataset cards, licence checks, dedup, validation for every set | Ongoing |
| 10 | Scale-up | Rented GPUs, DDP/FSDP, continued pretraining or distillation from an open base | Planned |
| 11 | Integration | Our model drives `genjutsu_swap`'s orchestrator; A/B against the rule-based policy on the same clips | Planned |

## 13. Component provenance

| Component | Ours or third-party | Trained by us? |
|---|---|---|
| Tokenizer (byte BPE) | Ours (code and training) | Yes, on TinyStories |
| Decoder LM (`llm_core`) | Ours | Yes (tiny prototype) |
| Training, evaluation, infra code | Ours | n/a |
| Similarity-transform maths (`genjutsu_swap/alignment`) | Ours | n/a (closed form) |
| Face maths engine and MCP server (`mathematical_engine/`) | Ours (uses numpy; OpenCV SQPnP for head pose) | n/a (closed form) |
| OpenRouter tool loop (`inference/`) | Ours; the models it calls are third-party | No |
| SCRFD detector, ArcFace, InSwapper (insightface) | Third-party | No; used only by the face-swap app and as baselines / outside judges |
| GFPGAN v1.4 | Third-party | No |
| SegFormer-B2 clothes segmentation (`genjutsu_swap/appearance`) | Third-party model; recolouring and masking logic ours | No |
| HyperSwap 1b 256 (`genjutsu_swap/swap/hyperswap.py`) | Third-party model (FaceFusion model set 3.3.0); wrapper ours | No |
| Mesh warp, photo detail transfer (`genjutsu_swap/swap/mesh_warp.py`) | Ours: landmark mesh, painter's-order visibility, bicubic resampling, low-pass relighting | n/a (closed form) |
| Beard removal (`MeshWarpSwapper.shave`), mouth keep (`pipeline.keep_original_mouth`) | Ours: fine-detail reduction, skin-lightness lift by normalised convolution, unsharp mask matched to the face's detail | n/a (closed form) |
| Far-side beard, hair lock, shot cuts (`pipeline.far_side_beard_mask`, `keep_original_hair`, `_is_shot_cut`), shirt edge (`appearance.editor.grow_shirt_edge`) | Ours: face-parsing silhouette, connected components, Bhattacharyya histogram distance | n/a (uses the existing SegFormer parsing) |
| SAM 2.1 small shirt tracking (`tools/track_masks.py`) | Third-party model (Meta); prompts, preprocessing and mask use ours | No |
| Video sharpening (`genjutsu_swap/enhance/`) | Ours: measured transfer curve, regularised inverse Fourier gain, detail transfer | n/a (closed form) |

## 14. Licence register

| Asset | Licence | Commercial use |
|---|---|---|
| TinyStories | CDLA-Sharing-1.0 | Allowed by the data licence; stories were generated by GPT-3.5/4, so review the generator's terms before commercial use of models trained on it |
| insightface packs (buffalo_l), InSwapper | Non-commercial research | No |
| GFPGAN v1.4 | Apache 2.0 code; StyleGAN2 parts under NVIDIA Source Code License (research or evaluation only) | No |
| SegFormer-B2 clothes (mattmdjaga/segformer_b2_clothes), used for shirt and hair edits | NVIDIA SegFormer licence (non-commercial research) | No |
| HyperSwap 1b 256 (huggingface.co/facefusion/models-3.3.0, CRC32 36312901), used with `--generator hyperswap` | ResearchRAIL / OpenRAIL-AS with use restrictions (see FaceFusion LICENSE.md) | No, not cleared |
| SAM 2.1 hiera small (huggingface.co/facebook/sam2.1-hiera-small), used by `tools/track_masks.py` | Apache 2.0 | Yes |
| transformers (Hugging Face) | Apache 2.0 | Yes |
| PyTorch, numpy, OpenCV, onnxruntime | BSD / Apache / MIT style | Yes |
| Future face data | Must be consent-based with documented rights | To be established with legal review |
