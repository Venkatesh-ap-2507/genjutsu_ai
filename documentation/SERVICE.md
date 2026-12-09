# Face-swap service: setup, API and testing

Replaces one person's face in a video with the face from a reference photo. Body, clothes, background and
audio stay as they are (optional steps: beard and earring removal, shirt and hair colour from the reference).
Everything runs locally; no cloud service is used. Research and model choice:
`documentation/research/2026-12-08-face-swap-options.md`.

## Architecture

```
user request ──> Assistant (rule-based planner; tool schemas ready for an LLM)
                   │  validate_inputs / start_faceswap / get_job_status / get_job_result
                   ▼
FastAPI (src/genjutsu_swap/service/api.py) ──> JobManager (background queue, one job at a time)
                   ▼
pipeline CLI (python -m genjutsu_swap.cli) ──> vision models (SCRFD, ArcFace, HyperSwap, SegFormer, SAM 2.1)
                   ▼
MP4 with original audio, tagged "AI-generated" in its metadata
```

The planner never touches pixels. To put an LLM in front later, give it `GET /api/faceswap/tools` and route
its function calls to `Assistant.call(name, arguments)`.

## Quality preset (default)

Measured on "2 2.mp4" (ArcFace similarity to the reference; Laplacian sharpness of the face box divided by the
original's):

Full 400-frame renders, same frames (front 125, talking 100, blink 154, turned 300 and 310, fast turn 335,
wide 395); side-by-side images in `outputs/comparison/`:

| Setting | Identity (mean) | Sharpness vs original, close-ups | Wide shot |
|---|---|---|---|
| previous (v17: 256 px swap + GFPGAN + detail match up to 3x) | 0.669 | 0.82 to 1.16 | 2.3x (over-sharpened) |
| quality preset (v18: pixel boost up to 768 px, no GFPGAN, detail match up to 1.5x) | 0.676 | 0.97 to 1.26 | 1.5x |
| quality preset (v19: as v18 plus jaw-contour pass, no photo texture, detail cap 1.0 for small faces) | 0.684 | 0.90 to 1.27 | 0.93x |

The gain is mainly natural sharpness without invented texture; identity is about the same (the raw swap
scores 0.80; beard removal and keeping the actor's mouth for lip-sync cost part of it).

- v19: the detail-match cap falls to 1.0 for faces under 150 px wide (wide shots), the quality preset
  turns the photo skin-texture step off (`--photo-detail 0`), and a wider black-hat pass along the jaw
  contour (`shave.jaw_edge`, default 1.6) lifts the old beard border.
- Pixel boost: the aligned face crop is taken at k x 256 px (k = face width / 256, up to 3) and split into
  k x k interleaved 256 px sub-images, each swapped by HyperSwap 1b and put back. The face is sharp with the
  reference's real features, so no restorer has to invent detail.
- The actor's own lips and inner mouth are kept (`keep_mouth`) for exact lip-sync.
- A face-map supervisor reverts any swapped face whose geometry breaks; the job fails rather than return an
  unswapped video when no face was swapped.

`preset: "fast"` uses the plain 256 px swap with the GFPGAN restorer (quicker, softer, lower identity).

## Install (macOS, Apple Silicon)

```bash
brew install ffmpeg python@3.12
cd new
python3.12 -m venv ../.venv
../.venv/bin/pip install -r requirements.txt
../.venv/bin/pip install -e . --no-deps
```

## Models (put in `new/models/`)

| File / folder | Source | Licence |
|---|---|---|
| `buffalo_l/` (SCRFD detector, ArcFace) | downloaded by insightface on first run | InsightFace non-commercial research |
| `hyperswap_1b_256.onnx` | https://huggingface.co/facefusion/models-3.3.0 (CRC32 36312901) | ResearchRAIL: research use, not cleared for products |
| `inswapper_128.onnx` (fallback generator) | InsightFace model zoo | InsightFace non-commercial research |
| `gfpgan_1.4.onnx` (fast preset only) | `GFPGANv1.4.pth` from github.com/TencentARC/GFPGAN releases, then `tools/export_gfpgan_onnx.py` | Apache-2.0 |
| `segformer_b2_clothes/` (shirt, hair, skin parsing) | https://huggingface.co/mattmdjaga/segformer_b2_clothes | NVIDIA SegFormer licence, non-commercial |
| `sam2.1_hiera_small/` (mask tracking) | https://huggingface.co/facebook/sam2.1-hiera-small | Apache-2.0 |

**Commercial use:** the swapper and detector weights above are research or non-commercial only. A commercial
release needs a legal decision or licensed replacements first (see the research report).

## Run

```bash
cd new
PYTHONPATH=src ../.venv/bin/python -m genjutsu_swap.service --port 8000
# API docs: http://127.0.0.1:8000/docs
```

Options: `--host` (default 127.0.0.1, this machine only), `--data` (uploads and jobs, default `outputs/service`),
`--cleanup-hours` (old uploads and jobs are deleted at start, default 24).

## API

| Method and path | Body | Returns |
|---|---|---|
| `POST /api/faceswap/upload` | multipart: `reference` (png/jpg/webp/bmp), `video` (mp4/mov/m4v/mkv/avi/webm, up to 10 min, 2 GB) | `upload_id`, video facts (width, height, fps, duration, frames, has_audio), reference facts (faces, warnings) |
| `POST /api/faceswap/process` | `{"upload_id": "...", "options": {...}}` | `job_id` |
| `GET /api/faceswap/status/{job_id}` | | `status` (queued, running, succeeded, failed, cancelled), `progress` 0..1, `message`, `summary` |
| `GET /api/faceswap/result/{job_id}` | | the MP4 (409 until ready) |
| `POST /api/faceswap/jobs/{job_id}/cancel` | | job status |
| `POST /api/faceswap/assist` | `{"message": "...", "upload_id": "..."}` or `{"message": "status?", "job_id": "..."}` | `reply`, the tool calls made (`steps`), `job_id` |
| `GET /api/faceswap/tools` | | function-calling schemas of the four tools |
| `GET /api/health` | | `{"ok": true, ...}` |

Options (all optional):

| Option | Default | Meaning |
|---|---|---|
| `preset` | `quality` | `quality` or `fast` |
| `target_seconds` | none | time where the person to replace shows the largest face; without it every face is swapped |
| `remove_beard` | true | remove the actor's beard (clean-shaven reference) |
| `remove_earrings` | true | remove earrings next to the swapped face |
| `keep_mouth` | true | keep the actor's lips and inner mouth for exact lip-sync |
| `match_appearance` | false | shirt colour, hair colour and skin tone from the reference |
| `swap_hard_poses` | true | also swap fast head turns |
| `execution` | `cpu` | `cpu` or `coreml` |
| `masks_dir` | none | folder inside `outputs/` with tracked masks (`shirt/`, `beard/`, `skin/`, `hair/`, `earring/`) made by `tools/track_masks.py` |
| `max_frames` | none | process only the first N frames (tests) |

Example:

```bash
curl -s -X POST 127.0.0.1:8000/api/faceswap/upload -F reference=@../Character.png -F "video=@../2 2.mp4"
curl -s -X POST 127.0.0.1:8000/api/faceswap/assist -H 'Content-Type: application/json' \
  -d '{"message": "Replace the man at 5 seconds, clean-shaven, no earring", "upload_id": "<id>"}'
curl -s 127.0.0.1:8000/api/faceswap/status/<job_id>
curl -s -o result.mp4 127.0.0.1:8000/api/faceswap/result/<job_id>
```

The assistant understands: a time (`at 5 seconds`, `0:12`), `clean-shaven` / `no beard` / `keep his beard`,
`keep the earring`, `shirt` / `polo` / `hair colour` / `skin tone` (appearance matching), `fast` / `preview`,
`coreml` / `gpu`, `first N frames`, and `status?` with a `job_id`.

## Testing

```bash
cd new
../.venv/bin/python -m pytest -q          # 157 tests; tests/test_service.py covers the API with a fake runner
```

Quality checks used for the delivered video: ArcFace identity of the swapped face against the reference,
face sharpness against the original frame, the face-map supervisor (pose, template fit, expression change in
mm), and side-by-side frames (original, reference, result) for front, turned, talking, smiling, blinking and
occluded shots.

## Known limitations

- A face swapper replaces the inner face. Hair shape (receding hairline) and body build stay the actor's.
- Frames where something covers the face (2 2.mp4, frames 189 to 192) keep the original face: the supervisor
  rejects the broken swap.
- Tracked masks (shirt, beard, hair, earring) need prompt points per shot (`configs/prompts/*.json`); they
  are made once per video with `tools/track_masks.py`.
- One job runs at a time; a 16 s 1080x1920 clip takes about 15 to 25 minutes on an M5 CPU while the Mac is
  awake. Jobs run under `caffeinate -i` so the Mac does not sleep (without it one job took 2.5 hours).
- In turned close-ups a faint shadow remains along the jaw where the actor's beard edge was (much lighter
  since v19's jaw-contour pass).
- Always set `target_seconds` to a time when the person to replace is on screen. Without it every face in
  the video is swapped, including other people.

## Future improvements

- A/B test hyperswap_1c_256 and alphaface_256 (FaceFusion model set; both research / non-commercial).
- FaceFusion-style occlusion masks (XSeg) so hands and hair in front of the face are kept instead of reverted.
- An LLM front end on `GET /api/faceswap/tools` (the tools are ready; the planner is rule-based by choice).
- Licensed or permissive models (GHOST, or commercial InsightFace terms) before any commercial use.
