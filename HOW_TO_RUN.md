# How to run

Genjutsu Swap replaces one person's face in a video with the face from a reference photo. It keeps the
original lip-sync, expressions and timing, and leaves everyone and everything else untouched. Everything
runs locally: no paid API and no cloud service.

## 1. Requirements

| Item | Needed |
|---|---|
| Computer | macOS on Apple Silicon (tested on an M5 with 16 GB RAM). Linux with Python 3.12 should also work (CPU). |
| Python | 3.12 |
| ffmpeg | `ffmpeg` and `ffprobe` on the PATH |
| Disk | about 3 GB for the models, plus space for videos |

```bash
brew install python@3.12 ffmpeg
```

## 2. Install

```bash
git clone https://github.com/Venkatesh-ap-2507/genjutsu_ai.git
cd genjutsu_ai
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

## 3. Download the models

The model weights are not in this repository (they are large, and their licences do not allow
redistribution). Put them in `models/`:

| Put at | Where to get it | Needed for | Licence |
|---|---|---|---|
| `models/buffalo_l/` (face detection, ArcFace) | downloaded automatically by insightface on first run | always | InsightFace, non-commercial research |
| `models/hyperswap_1b_256.onnx` (face swap) | https://huggingface.co/facefusion/models-3.3.0 | always | ResearchRAIL, research use |
| `models/segformer_b2_clothes/` (shirt, hair, skin parsing) | https://huggingface.co/mattmdjaga/segformer_b2_clothes | appearance matching | NVIDIA SegFormer, non-commercial |
| `models/sam2.1_hiera_small/` (mask tracking) | https://huggingface.co/facebook/sam2.1-hiera-small | tracked masks | Apache-2.0 |
| `models/gfpgan_1.4.onnx` (face restorer) | `GFPGANv1.4.pth` from https://github.com/TencentARC/GFPGAN/releases, then `python tools/export_gfpgan_onnx.py` | `fast` preset only | Apache-2.0 |

Commands for the Hugging Face models:

```bash
curl -L -o models/hyperswap_1b_256.onnx \
  https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx
python -c "from huggingface_hub import snapshot_download as d; d('mattmdjaga/segformer_b2_clothes', local_dir='models/segformer_b2_clothes')"
python -c "from huggingface_hub import snapshot_download as d; d('facebook/sam2.1-hiera-small', local_dir='models/sam2.1_hiera_small')"
```

**Commercial use:** the face swap and face detection weights are for research or non-commercial use only.
Get a legal decision or licensed replacements before any commercial release.

## 4. Check the install

```bash
pytest -q
```

All tests should pass (some are skipped when a model is missing).

## 5. Run the API (recommended)

```bash
PYTHONPATH=src python -m genjutsu_swap.service --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive API page.

Swap a face in four calls:

```bash
# 1. Upload the character photo and the video
curl -s -X POST 127.0.0.1:8000/api/faceswap/upload -F reference=@character.png -F video=@clip.mp4
#    returns an upload_id

# 2. Start the job. target_seconds = a time when the person to replace is clearly on screen
curl -s -X POST 127.0.0.1:8000/api/faceswap/process -H 'Content-Type: application/json' \
  -d '{"upload_id": "<upload_id>", "options": {"target_seconds": 5}}'
#    returns a job_id

# 3. Check progress
curl -s 127.0.0.1:8000/api/faceswap/status/<job_id>

# 4. Download the result when status is "succeeded"
curl -s -o result.mp4 127.0.0.1:8000/api/faceswap/result/<job_id>
```

Or describe what you want in plain words (instead of step 2):

```bash
curl -s -X POST 127.0.0.1:8000/api/faceswap/assist -H 'Content-Type: application/json' \
  -d '{"message": "Replace the man at 5 seconds, clean-shaven, no earring", "upload_id": "<upload_id>"}'
```

**Important:** always set `target_seconds` (or say "at N seconds"). Without it, every face in the video is
swapped, including other people.

All options and endpoints: [documentation/SERVICE.md](documentation/SERVICE.md).

## 6. Run from the command line (alternative)

```bash
PYTHONPATH=src python -m genjutsu_swap.cli \
  --source character.png --target clip.mp4 --target-frame 5 \
  --generator hyperswap --swap-backend hybrid --face-mapping \
  --pixel-boost auto --no-restore --detail-max-gain 1.5 --photo-detail 0 \
  --shave --keep-mouth --remove-earrings --swap-hard-poses \
  --output outputs/result.mp4 --qc-report outputs/qc.json
```

On a Mac, prefix long runs with `caffeinate -i` so the computer does not sleep during the job.

## 7. Optional: change shirt and hair colour

The face swap works on any video without extra setup. To also recolour the shirt and hair, make tracked masks
once per video: mark a few points on each shot in a prompt file (examples in `configs/prompts/`), then run:

```bash
python tools/track_masks.py --video clip.mp4 --prompts configs/prompts/my_shirt.json --out outputs/masks/shirt
```

Repeat for `beard`, `skin`, `hair` and `earring` as needed, then pass `"match_appearance": true` and
`"masks_dir": "outputs/masks"` in the job options.

## 8. Speed and limits

- About 15 to 25 minutes per 16 s of 1080p video on an Apple M5 (CPU).
- The face, lip-sync and expressions change. Hair shape and body build stay the original actor's.
- Frames where the face is covered by a hand or object keep the original face.
- One person is replaced per job.
- Every output video is tagged as AI-generated in its metadata. Use only faces and videos you have the
  rights and consent to use.
