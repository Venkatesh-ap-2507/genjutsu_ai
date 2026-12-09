# Video face swap: options, licences and diagnosis (08/12/2026)

Checked against primary sources (GitHub READMEs, LICENSE files, Hugging Face repos, FaceFusion docs) on 08/12/2026. Nothing was installed for this research.

## 1. Why the current output falls short (measured on "2 2.mp4")

ArcFace (buffalo_l) cosine similarity of the swapped face to `Character.png`, and Laplacian sharpness of the face box:

| Frame | Original vs ref | v17 vs ref | HyperSwap raw | inswapper raw | Sharpness orig | v17 | HyperSwap raw | HyperSwap pixel boost x3 |
|---|---|---|---|---|---|---|---|---|
| 125 (close, front) | -0.01 | 0.65 | 0.79 | 0.89 | 29.8 | 26.1 | 5.2 | 29.0 (id 0.79) |
| 300 (close, turned) | 0.04 | 0.66 | 0.81 | 0.91 | 26.2 | 24.9 | 6.2 | 34.5 (id 0.81) |
| 380 (wide) | 0.04 | 0.60 | 0.76 | 0.90 | 65 to 94 | 168 | 38 to 41 | 62 (id 0.66) |

Causes:
1. **Resolution.** The swappers output 128 or 256 px; the face in the close-ups is about 600 px wide, so the raw swap is very soft (sharpness 5 to 8 against 24 to 44).
2. **Restoration invents detail.** GFPGAN hides that softness by generating wrinkles and texture that are not in the reference, and it lowers identity (0.80 raw to about 0.66 in v17). This is the "generated features" complaint.
3. **Over-sharpening in wide shots.** The detail-matching step makes small faces 2.5x sharper than the original.
4. **Shape-only limits.** A face swapper changes the inner face only. Hair shape, beard outside the face, earring and body build stay the actor's unless separate steps handle them (v15 to v17 added hair colour, earring removal and beard cleanup).

Fix found: **pixel boost** (as in FaceFusion). The aligned crop is taken at 768 px and split into 9 interleaved 256 px sub-images, each swapped by the same model and put back. Sharpness then matches the original with the reference's real features, no restoration model and no checkerboard (checked at 4x zoom).

Note: inswapper scores higher on ArcFace partly because it is driven by the same ArcFace embedding used to score it; treat its lead as an upper bound, not proof.

## 2. Comparison

| Project | Swap models and resolution | Video | Local API | Apple Silicon | Code licence | Weights licence | Recommendation |
|---|---|---|---|---|---|---|---|
| FaceFusion 3.9.2 | hyperswap 1a/1b/1c 256, inswapper 128, simswap 256/512, ghost 1/2/3 256, blendswap 256, uniface 256, hififace 256, alphaface 256; pixel boost to 1024 | Yes, job system, face tracker, xseg occlusion and BiSeNet region masks, LivePortrait expression restorer | CLI and job runner, no REST API | CoreML and CPU | OpenRAIL-AS | Per model: hyperswap ResearchRAIL; inswapper, simswap, blendswap, alphaface Non-Commercial; ghost Apache-2.0 | Best reference framework; techniques adopted here |
| Deep-Live-Cam 2.1.6 | inswapper 128 + GFPGAN | Yes | CLI marked unmaintained, mainly GUI | CoreML documented | AGPL-3.0 | inswapper non-commercial | No gain |
| InsightFace inswapper_128 | 128 | Frame by frame | Python package | ONNX | MIT | Non-commercial research only | Identity-strong fallback |
| inswapper-512-live | 512 | n/a | No public weights | n/a | n/a | Academic or personal testing only | Not available |
| SimSwap | 224, 512 beta | Yes | PyTorch scripts, CUDA-oriented | Not documented | CC-BY-NC 4.0 | CC-BY-NC 4.0 | Lower identity (0.61 in CASIA 2026) |
| SocAIty face2face | Wraps inswapper + GFPGAN/GPEN | Yes | Python SDK and OpenAPI service (APIPod) | CPU | MIT | Inherits inswapper terms | Thin wrapper |
| GHOST | AEI-Net, 256 | Yes | PyTorch | Not documented (ONNX via FaceFusion) | Apache-2.0 | Apache-2.0 | Only permissive swapper; still needs non-commercial InsightFace detector/recogniser |
| AlphaFace (01/2026) | 256 | Via FaceFusion | Via FaceFusion | ONNX | MIT | Non-Commercial (FaceFusion label) | Only new candidate worth an A/B test |
| CanonSwap, DynamicFace, LivingSwap, HiFiVFS, VividFace, DreamID-V, DiffSwap, REFace, Face-Adapter | Diffusion / DiT or research code | Mixed | CUDA research code or no weights | No | Mixed | Mostly academic or unreleased | Not usable on a 16 GB Mac |
| Wan2.2-Animate-14B, VACE 14B | Whole-character replacement | Yes | Scripts | Officially CUDA; about 28 GB+ | Apache-2.0 | Apache-2.0 | Not feasible on this Mac (would change hair and build) |

Hosted services (Segmind HyperSwap, socaity.ai, Picsi.ai) exist; their pricing could not be verified and they are not used.

## 3. Licences that apply to this project today

| Component | Licence | Commercial use |
|---|---|---|
| hyperswap_1b_256 | ResearchRAIL (full text not retrievable) | Not cleared |
| inswapper_128, buffalo_l (SCRFD, ArcFace) | InsightFace non-commercial research | No; commercial licence via InsightFace |
| GFPGAN 1.4 | Apache-2.0 | Yes |
| SegFormer B2 clothes | NVIDIA SegFormer licence, non-commercial | No |
| SAM 2.1 | Apache-2.0 | Yes |

Any commercial release needs a legal decision on the swapper and detector models first.

## 4. Sources

FaceFusion repo, docs licences page, changelog and face_swapper/core.py; facefusion-labs hyperswap README and LICENSE; huggingface.co/facefusion/models-3.3.0; github.com/hacksider/Deep-Live-Cam; github.com/deepinsight/insightface and inswapper-512-live; github.com/neuralchen/SimSwap; github.com/SocAIty/face2face; github.com/ai-forever/ghost; github.com/andrewyu90/Alphaface_Official and arXiv 2601.16429; CASIA benchmark arXiv 2605.00883; Wan-AI/Wan2.2-Animate-14B; ali-vilab/VACE.
