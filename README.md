# AI-Based Video Face-Swapping Model (Reference: Higgsfield Genjutsu)

We aim to develop an AI-based video face-swapping model inspired by the capabilities of Higgsfield Genjutsu.

Our approach is to build an advanced AI system powered by a Large Language Model (LLM), which will handle mathematical reasoning, vector calculations, facial feature analysis, and coordination of the face-swapping process.

## Proposed Working Architecture

1. **Face Detection:** Identify and extract the original face from each video frame.
2. **Facial Vector Representation:** Convert the detected facial features into numerical vector representations (embeddings) using deep learning models.
3. **Reference Face Analysis:** Analyze the reference image and generate its corresponding facial vector representation.
4. **LLM-Based Mathematical Calculation Engine:** Develop an LLM-based mathematical reasoning engine that can perform and manage the mathematical calculations required for face swapping. This engine will:
   - Analyze the vector representations of the original and reference faces.
   - Calculate facial feature differences and vector similarities.
   - Determine the mathematical transformations required to map the reference face onto the original face.
   - Calculate alignment, scaling, rotation, and facial landmark transformations.
   - Coordinate the calculations required to maintain facial consistency across video frames.
5. **Facial Feature Mapping:** Use the calculated transformations to map the reference face onto the original face while preserving expressions, facial movements, and orientation.
6. **Face Replacement:** Generate the transformed face and integrate it into the original video.
7. **Video Reconstruction:** Reconstruct the final video while maintaining lighting, skin texture, expressions, head movements, and temporal consistency.

## Role of the LLM

The LLM will serve as the central intelligence and mathematical reasoning engine of the proposed system. Unlike a conventional face-swapping pipeline, our objective is to develop an LLM that can understand facial vector representations, perform mathematical reasoning, calculate the required transformations, and coordinate the complete face-swapping workflow.

The mathematical calculation engine will be integrated with specialized computer vision and deep learning models to process facial embeddings and execute the calculated transformations.

## Reference Model

Higgsfield Genjutsu: https://higgsfield.ai/genjutsu

Higgsfield Genjutsu serves as our reference for understanding AI-powered video transformation using reference images while maintaining original motion and scene consistency.

Our objective is to develop our own AI architecture with an LLM-powered mathematical calculation engine that can analyze facial vectors, calculate transformations, and perform high-quality, reference-based video face swapping.

## Project Layout

```
src/genjutsu_swap/
  detection/      1. face + landmark detection (SCRFD)            implemented
  embedding/      2-3. identity embeddings (ArcFace), similarity  implemented
  alignment/      4. scale / rotation / translation (Umeyama)     implemented
  swap/           5-6. identity swap generator (InSwapper)        implemented
  temporal/       7. face tracking + landmark smoothing per face  implemented
  blending/       7. feathered paste-back (Poisson to do)          partial
  restoration/    7. GFPGAN v1.4 face restoration (ONNX)          implemented
  video/          read / write frames, ffmpeg H.264 + audio       implemented
  orchestrator/   LLM role: accept / retry / keep per face        rule-based default, LLM stub
  pipeline.py     full video pipeline                             implemented
  cli.py          command line entry point
tools/export_gfpgan_onnx.py   one-time GFPGAN weights -> ONNX conversion
configs/default.yaml   thresholds and backends
tests/                 unit tests for the implemented parts
data/, models/         inputs, outputs and weights (git-ignored)
```

## Setup

```bash
cd new
../.venv/bin/pip install -e ".[dev]"          # core + pytest
../.venv/bin/pip install -e ".[models]"       # insightface + onnxruntime, when wiring models
../.venv/bin/pytest
```

Face restoration needs a one-time conversion of the official GFPGAN v1.4 weights
(torch is used only for this step, not when swapping):

```bash
../.venv/bin/pip install -e ".[export]"
../.venv/bin/pip install --no-deps gfpgan==1.3.8
curl -L -o models/GFPGANv1.4.pth https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth
../.venv/bin/python tools/export_gfpgan_onnx.py
```

Set `restoration.enabled: false` in the config to skip it.

## Usage

**API service (recommended):** `PYTHONPATH=src ../.venv/bin/python -m genjutsu_swap.service --port 8000`, then
upload, process, status and result over HTTP, or send a plain-language request to `/api/faceswap/assist`.
Setup, models, licences, endpoints and options: `documentation/SERVICE.md`. Research and model choice:
`documentation/research/2026-12-08-face-swap-options.md`.

**Quality preset on the command line:** add `--pixel-boost auto --no-restore --detail-max-gain 1.5` (HyperSwap at
up to 768 px, no GFPGAN restorer, which invents texture and lowers identity). `--execution coreml` uses the
Apple GPU / Neural Engine for the swap model.

Swap one person only, and match the reference's shirt colour and greying hair:

```bash
../.venv/bin/python -m genjutsu_swap.cli --source ref.png --target clip.mp4 \
  --target-frame 5 --match-appearance --output outputs/out.mp4 --qc-report outputs/qc.json
```

- `--target-frame 5`: the person to replace is the largest face 5 s into the clip (or `--target-face photo.png`).
  Only faces matching that person (ArcFace cosine, computed by the maths engine) are swapped.
- Every face is checked by the maths engine before swapping: template fit RMSE, head pitch and roll. Broken
  landmarks (for example a half-visible face at the frame edge) are left untouched instead of being pasted wrongly.
- `--match-appearance` needs `models/segformer_b2_clothes` (non-commercial licence). It recolours the shirt and
  greys the hair. It cannot change hair shape, hairline or body build.
- `--generator hyperswap` uses HyperSwap 1b (256 px, `models/hyperswap_1b_256.onnx`, use-restricted licence)
  instead of InSwapper (128 px): sharper eyes, nose and lips, closer to the actor's expression.
- `--swap-backend hybrid` adds the reference photo's own fine detail (skin texture, stubble, fine lines) on top of
  the swapped face: the photo is warped onto the face by a 68-landmark 3D mesh and only its high-frequency
  lightness is transferred, relit by the frame. `--swap-backend mesh` swaps with the warped photo alone (no
  network): sharp, but the photo's own expression (for example a smile) is baked into its pixels.
- `--face-mapping` maps every swapped face as facial objects (2D masks, 3D head frame) and supervises it: swaps
  that are not a well-formed face are reverted, expression preservation is measured per frame (mouth opening,
  eye shape, whole-face shape change in mm), hair greying is placed by 3D head position (temples and sides), and
  the mapped neck, jaw and cheeks are protected from the shirt recolour. Results go into `--qc-report`.
- `--shirt-masks DIR` recolours the shirt inside per-frame masks tracked through each shot with SAM 2.1
  (`models/sam2.1_hiera_small`, Apache-2.0) instead of the colour rules, which miss the shirt in back views and
  can catch bare arms. Make the masks once per video from a few prompt points per shot:
  `python tools/track_masks.py --video "../2 2.mp4" --prompts configs/prompts/2_2_shirt.json --out outputs/masks/shirt`.
- `--shave` (hybrid) reduces the actor's beard for a clean-shaven reference while keeping the face's own texture
  and light: only dark fine detail (hairs) is reduced, bright skin texture is kept, and the coarse darkness is
  lifted towards the skin lightness measured on the cheeks. `--beard-masks DIR` does the same without landmarks
  inside tracked masks (tools/track_masks.py, e.g. `configs/prompts/2_2_beard.json`) where the face is seen
  from behind and cannot be detected. `--keep-mouth` (hybrid) keeps the actor's own lips and inner mouth, because
  swap networks close open mouths (crying, shouting, speech); a motion-blurred kept mouth is sharpened up to
  the detail level of the swapped face around it.
- With `--shave` and face mapping, the far side of a turned face (outside the jaw landmarks) is shaved too, using
  face parsing for the real silhouette, and a lock of the actor's hair lying over the forehead is kept from
  the original frame instead of being painted over. Shirt masks grow over the thin fringe at their edge, and
  never cover the shaved lower face. Landmark smoothing is reset at every shot cut (colour histogram distance),
  so a face in the same place in two shots is never blended into a double image.
- `--skin-masks DIR` (tracked masks of the person's own ear and neck, e.g. `configs/prompts/2_2_skin.json`): a beard
  seen from behind (`--beard-masks`) is turned into that skin's colour and brightness with the cheek's shading
  kept, instead of being lifted towards a grey guess.
- `--swap-hard-poses` also swaps faces whose landmarks fail the maths check (a fast head turn, motion blur): the
  swap runs, the 68-landmark steps are skipped, hair in front of the face is kept from the original frame,
  and the face-map supervisor still reverts a result that is not a well-formed face.
- With `--shave`, the beard is removed before the photo's skin detail is added, and the detail match is kept off
  the shaved area, so cheeks get the reference's real skin texture instead of amplified stubble.
- The shave also lifts the thin dark line the old beard's outer edge leaves along the jaw and up the cheek
  (morphological black-hat in a band around the shaved region; broad natural shadows are kept).
- `--remove-earrings`: the stud or hoop on the visible ear lobe (found from the jaw landmarks, the side away
  from the nose) is detected as a compact bright or gold blob against the local skin median and inpainted.
  Faces without 68 landmarks (hard poses) and frames where the face is not swapped keep theirs.
- Shots where his face is turned away or turning fast have no landmarks or face map, so they use tracked masks
  (`tools/track_masks.py`): `--hair-masks` (`configs/prompts/2_2_hair.json`) gives his hair the same brown,
  salt-and-pepper colour there (greyer towards the sides and nape), `--earring-masks`
  (`configs/prompts/2_2_earring.json`) fills the earring from the surrounding skin, and
  `configs/prompts/2_2_beard_early.json` / `2_2_skin_early.json` add the opening over-the-shoulder shots to
  the beard and ear-skin masks (run with the same `--out`; overlapping shots are combined).
- `appearance.hair_brown` (default 0.7) tints the actor's black hair to the reference's dark brown; the grey
  temples from `temple_amount` stay grey. Hair shape (receding hairline) is not changed.
- The shirt's blurred edge gets a soft colour matte (each edge pixel's share of shirt is read from LAB b*), so no
  original-colour fringe is left where the shirt meets skin or hair.
- In `tools/track_masks.py` prompt files, shots that overlap are combined, so a second object (for example a
  face that turns towards the camera for a few frames) can be added as its own short shot.

```bash
../.venv/bin/genjutsu-swap \
  --source data/input/reference.png \
  --target data/input/test_clip.mp4 \
  --output data/output/test_clip_swapped.mp4
```

Add `--max-frames 50` for a quick test. It prints a JSON summary: faces swapped, faces left
original, retries and identity similarity. Settings live in `configs/default.yaml`.
Model weights download to `models/` on first run (about 840 MB, non-commercial licence; the GFPGAN file is made by the export step above).
ffmpeg is needed for H.264 output with the original audio; without it the output is
an OpenCV mp4v file with no audio.

---

# Custom multimodal model (research prototype)

`src/custom_frontier_model/` is our own model code, built and trained from scratch in PyTorch.
Current state: Phase 3, a 5.5M-parameter language model trained on TinyStories. It is a prototype,
not a frontier model. Design, measured hardware, compute estimates and roadmap:
[documentation/ARCHITECTURE.md](documentation/ARCHITECTURE.md). Decisions: [documentation/decisions/](documentation/decisions/).

```bash
../.venv/bin/python scripts/inspect_hardware.py                      # Phase 1: record hardware
../.venv/bin/python scripts/estimate_compute.py --table --tflops 3.7 # cost before training
../.venv/bin/python scripts/prepare_tinystories.py                   # 19 MB set; --variant full for 1.9 GB (small.yaml)
../.venv/bin/python scripts/train_lm.py --config configs/llm/tiny.yaml   # about 4 min on an M5; rerun resumes
../.venv/bin/python scripts/eval_lm.py runs/tiny/best.pt             # appends to experiments/lm_eval_results.jsonl
../.venv/bin/python scripts/sample_lm.py runs/tiny/best.pt --prompt "Once upon a time"
../.venv/bin/pytest tests/frontier
```

## Facial object mapping (2D masks, 3D geometry, depth, supervision)

Every facial component becomes its own object (eyes, lids, iris, brows, nose parts, lips, cheeks, forehead,
hairline, jaw, ears, hair, neck) with a mask, 3D coordinates in mm, depth, mesh, curvature and a vector.
Estimated parts (iris, ears, neck, hair volume) are labelled as estimates.

```bash
../.venv/bin/python scripts/face_map.py --image ../photo.png --out outputs/face_map
../.venv/bin/python scripts/face_map.py --image ../clip.mp4 --time 5 --reference ../photo.png --out outputs/f5
../.venv/bin/python scripts/face_map.py --video ../clip.mp4 --target-frame 5 --every 2 --out outputs/video_map
```

Outputs: `overlay.png`, `depth.png`, `face_objects.obj` (open in any 3D viewer), `face_map.json`
(objects, relations, supervision); for video, `overlay.mp4`, `frames.jsonl`, `summary.json`.
In Claude Code, ask for the `face_object_map` or `compare_face_objects` tools.

## Face maths engine (use it from Claude Code or OpenRouter)

Exact face-geometry maths for a large model to call: alignment to ArcFace/FFHQ templates, rotations and head pose,
projection and depth, mesh checks, landmark metrics, vector and matrix ops. The model plans; our code computes;
every result carries its own checks.

- **Claude Code:** the `face-math` MCP server is registered in `Genjustic/.mcp.json`. Start `claude` in the
  `Genjustic` folder, approve the server once, then ask, for example, "estimate head pose for these 5 landmarks in a
  640x480 image". Check with `claude mcp get face-math`.
- **OpenRouter:**

```bash
export OPENROUTER_API_KEY=...   # never commit it
../.venv/bin/python scripts/face_math_agent.py --model <openrouter-model-id> --show-calls \
  "Align these landmarks to arcface_112: [[38,51],[73,51],[56,71],[41,92],[71,92]]"
```
