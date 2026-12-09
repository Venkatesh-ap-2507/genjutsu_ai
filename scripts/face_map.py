"""Multi-layer facial object mapping (2D masks, 3D geometry, depth, relations, supervision).

Image:      ../.venv/bin/python scripts/face_map.py --image face.png --out outputs/face_map
Reference:  ... --image frame.png --reference ref.png          (object-by-object comparison)
Video:      ... --video clip.mp4 --target-frame 5 --every 2   (follows one person; overlay video)
Video time: ... --image clip.mp4 --time 5.0                   (map one frame of a video)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2


def read_image(path: Path, time_s: float | None):
    if time_s is None:
        img = cv2.imread(str(path))
    else:
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000)
        ok, img = cap.read()
        img = img if ok else None
    if img is None:
        sys.exit(f"cannot read {path}")
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=Path)
    p.add_argument("--time", type=float, default=None, help="with --image pointing at a video: seconds into it")
    p.add_argument("--reference", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--target-frame", type=float, default=None, help="video: follow the largest face at this time")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--face", type=int, default=0, help="image: which face (0 = largest)")
    p.add_argument("--out", type=Path, default=Path("outputs/face_map"))
    p.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    a = p.parse_args()

    from custom_frontier_model.facial_intelligence import render
    from custom_frontier_model.facial_intelligence.mapper import FaceObjectMapper
    from custom_frontier_model.spatial_intelligence.compare import compare_maps
    from custom_frontier_model.supervisory_model.checks import supervise

    a.out.mkdir(parents=True, exist_ok=True)
    mapper = FaceObjectMapper(a.models)

    if a.video:
        from custom_frontier_model.facial_intelligence.video_map import map_video
        choose = None
        if a.target_frame is not None:
            import numpy as np
            from genjutsu_swap.embedding import ArcFaceEmbedder
            from genjutsu_swap.types import Face
            emb = ArcFaceEmbedder(models_dir=a.models)
            first = mapper.landmarker.detect(read_image(a.video, a.target_frame))
            if not first:
                sys.exit("no face at --target-frame")
            tgt = emb.embed(read_image(a.video, a.target_frame), Face(bbox=first[0].bbox, landmarks=first[0].kps5, score=first[0].score))

            def choose(frame, faces):
                sims = [float(np.dot(emb.embed(frame, Face(bbox=f.bbox, landmarks=f.kps5, score=f.score)), tgt)) for f in faces]
                j = int(np.argmax(sims))
                return j if sims[j] >= 0.3 else None

        def prog(d, t):
            if d % 20 == 0:
                print(f"\r  frame {d}/{t}", end="", file=sys.stderr, flush=True)

        stats = map_video(mapper, a.video, a.out, a.every, a.max_frames, choose, prog)
        print(file=sys.stderr)
        raw = a.out / "overlay_raw.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "20", str(a.out / "overlay.mp4")], check=False)
        if (a.out / "overlay.mp4").exists():
            raw.unlink()
        print(json.dumps(stats, indent=1))
        return

    img = read_image(a.image, a.time)
    maps = mapper.map_image(img)
    if len(maps) <= a.face:
        sys.exit("no face found")
    fm = maps[a.face]
    sup = supervise(fm)
    report = {**fm.to_json(), "supervision": sup}
    cv2.imwrite(str(a.out / "overlay.png"), render.overlay(img, fm))
    cv2.imwrite(str(a.out / "depth.png"), render.depth_image(img, fm))
    render.export_obj(fm, a.out / "face_objects.obj")
    if a.reference:
        ref = read_image(a.reference, None)
        rmaps = mapper.map_image(ref)
        if not rmaps:
            sys.exit("no face in the reference")
        report["comparison_with_reference"] = compare_maps(rmaps[0], fm, "reference", "target")
        cv2.imwrite(str(a.out / "reference_overlay.png"), render.overlay(ref, rmaps[0]))
    (a.out / "face_map.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"objects": len(fm.objects), "supervision_score": sup["score"], "passed": sup["passed"],
                      "guidance": sup["guidance"], "outputs": sorted(str(x) for x in a.out.iterdir())}, indent=1))


if __name__ == "__main__":
    main()
