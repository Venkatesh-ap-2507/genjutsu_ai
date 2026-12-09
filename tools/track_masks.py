"""Track an object (e.g. one person's shirt) through a video with SAM 2, from a few prompt points per shot.

  python tools/track_masks.py --video "../2 2.mp4" --prompts configs/prompts/2_2_shirt.json --out outputs/masks/shirt

Writes one 8-bit PNG per frame (255 = object, soft edges kept), named 000000.png ... . Frames outside
every shot get an empty mask, unless a mask from an earlier run is already there. Model: facebook/sam2.1-hiera-small in models/ (Apache-2.0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Sam2VideoModel, Sam2VideoProcessor
from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_processor() -> Sam2VideoProcessor:
    """The prompt-handling half of Sam2VideoProcessor, without its torchvision-based image processors.

    Frame preprocessing (resize to 1024 square, ImageNet normalisation, per the model's
    preprocessor_config.json) and mask upsampling are done here in plain torch instead.
    """
    p = object.__new__(Sam2VideoProcessor)
    p.target_size, p.point_pad_value = 1024, -10
    return p


def preprocess(frames: list[np.ndarray]) -> torch.Tensor:
    x = np.stack([cv2.resize(f, (1024, 1024), interpolation=cv2.INTER_LINEAR) for f in frames])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def read_frames(path: Path, start: int, end: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(end - start + 1):
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def track_shot(model, processor, frames, prompts, start, device) -> np.ndarray:
    h, w = frames[0].shape[:2]
    session = Sam2VideoInferenceSession(video=preprocess(frames).to(device), video_height=h, video_width=w,
                                        inference_device=device, video_storage_device=device,
                                        inference_state_device=device, dtype=torch.float32)
    for p in prompts:
        processor.add_inputs_to_inference_session(
            inference_session=session, frame_idx=p["frame"] - start, obj_ids=1,
            input_points=[[p["points"]]], input_labels=[[p["labels"]]])
    first = min(p["frame"] for p in prompts) - start
    logits = np.full((len(frames), h, w), -20.0, np.float32)
    for reverse in (False, True):
        for out in model.propagate_in_video_iterator(session, start_frame_idx=first, reverse=reverse):
            m = F.interpolate(out.pred_masks.float(), size=(h, w), mode="bilinear", align_corners=False)
            logits[out.frame_idx] = m[0, 0].cpu().numpy()
    return logits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "sam2.1_hiera_small")
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Sam2VideoModel.from_pretrained(str(a.model)).to(device).eval()
    processor = make_processor()
    spec = json.loads(a.prompts.read_text())
    n = int(cv2.VideoCapture(str(a.video)).get(cv2.CAP_PROP_FRAME_COUNT))
    a.out.mkdir(parents=True, exist_ok=True)
    done = set()
    for shot in spec["shots"]:
        frames = read_frames(a.video, shot["start"], shot["end"])
        with torch.no_grad():
            logits = track_shot(model, processor, frames, shot["prompts"], shot["start"], device)
        for k, lg in enumerate(logits):
            prob = (1.0 / (1.0 + np.exp(-np.clip(lg, -20, 20))) * 255).astype(np.uint8)
            path = a.out / f"{shot['start'] + k:06d}.png"
            if shot["start"] + k in done:  # shots that overlap (a second object) are combined
                prob = np.maximum(prob, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
            cv2.imwrite(str(path), prob)
            done.add(shot["start"] + k)
        cover = (logits > 0).mean(axis=(1, 2))
        print(f"shot {shot['start']}-{shot['end']}: object covers {cover.min():.1%}..{cover.max():.1%} of the frame", flush=True)
    h, w = frames[0].shape[:2]
    for i in range(n):
        # Frames outside this prompt file's shots keep a mask an earlier run wrote (another prompt file for the
        # same --out); only missing ones get an empty mask.
        if i not in done and not (a.out / f"{i:06d}.png").exists():
            cv2.imwrite(str(a.out / f"{i:06d}.png"), np.zeros((h, w), np.uint8))


if __name__ == "__main__":
    main()
