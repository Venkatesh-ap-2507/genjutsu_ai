"""Shirt colour and hair greying for the swapped person (beyond the face swap).

A face swap only replaces the inner face. To match a reference's clothing and
hair we segment each frame with SegFormer-B2 "clothes" (labels: hair,
upper-clothes, face, arms, ...) and edit pixels inside those masks:

- shirt: upper-clothes pixels whose colour is not the other person's light-blue
  gown or bare skin are recoloured to the reference shirt's hue and
  saturation; brightness is scaled, so folds and shadows are kept.
- hair: hair pixels above the eye line and near the target person's face are
  desaturated and partly lifted towards grey, more at the temples, using the
  hair's own fine texture so it reads as salt-and-pepper rather than flat.

Third-party model: mattmdjaga/segformer_b2_clothes, under the NVIDIA SegFormer
licence (non-commercial research use). Hair shape (e.g. a receding hairline)
cannot be changed by recolouring; that needs a generative model.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

HAIR, UPPER_CLOTHES, FACE, LEFT_ARM, RIGHT_ARM = 2, 4, 11, 14, 15
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def _hsv_full(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV_FULL).astype(np.float32)  # H in 0..255


def shirt_mask(p: np.ndarray, bgr: np.ndarray, min_prob: float = 0.6, min_blob_px: int = 3000) -> np.ndarray:
    """Pixels to recolour: confident upper-clothes that are not skin, the gown, or white/grey.

    Colour rules (measured on the test clip, hue on a 0..255 wheel):
    - the other person's gown is light blue (hue 149..154): whole connected regions
      that are mostly that blue are dropped, and blue pixels are dropped anywhere;
    - white trim and the bandage are near-neutral (saturation < 40 or bright and pale);
    - out-of-focus hands are often labelled clothes. Skin is yellower and redder
      than maroon/purple cloth in LAB, so each frame fits a small colour model of
      its own skin (face/arm labels) and its own cloth and keeps only pixels the
      model says are cloth (see _not_skin_probability).
    """
    hsv = _hsv_full(bgr)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    skin_p = p[FACE] + p[LEFT_ARM] + p[RIGHT_ARM]
    gown = (H > 115) & (H < 165)
    # The swapped man's shirt is maroon/purple: hue 160..255 or 0..14 in every shot of the test clip.
    # Warm hues (15..115: skin, brown hair, the yellow blanket) labelled "clothes" are never his shirt.
    warm = (H >= 15) & (H <= 115)
    neutral = (S < 40) | ((S < 60) & (V > 125))
    hard = (p[UPPER_CLOTHES] > min_prob) & (skin_p < 0.2) & ~neutral & ~warm

    n, labels = cv2.connectedComponents(hard.astype(np.uint8), connectivity=8)
    if n > 1:
        blue_frac = np.bincount(labels.ravel(), weights=gown.ravel(), minlength=n) / np.maximum(
            np.bincount(labels.ravel(), minlength=n), 1)
        hard &= ~np.isin(labels, np.flatnonzero(blue_frac > 0.4))
    hard &= ~gown
    # Fill pinholes: in dark folds saturation hovers around the neutral cut-off, and scattered unrecoloured
    # pixels read as black speckle. Closing fills holes a few pixels wide; nails are removed later by colour.
    hard = cv2.morphologyEx(hard.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool) & ~warm & ~gown

    not_skin = _not_skin_probability(bgr, skin_p > 0.8, hard)
    m = cv2.erode(hard.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32) * not_skin
    m = _drop_small_blobs(m, min_px=min_blob_px)
    return m * _cloth_inlier(bgr, m)


def shirt_mask_fast(p: np.ndarray, bgr: np.ndarray, max_side: int = 960) -> np.ndarray:
    """shirt_mask on a downscaled frame (the mask is soft and blurred anyway), resized back."""
    h, w = bgr.shape[:2]
    k = int(np.ceil(max(h, w) / max_side))
    if k <= 1:
        return shirt_mask(p, bgr)
    small = cv2.resize(bgr, (w // k, h // k), interpolation=cv2.INTER_AREA)
    ps = np.ascontiguousarray(p[:, ::k, ::k][:, :small.shape[0], :small.shape[1]])
    m = shirt_mask(ps, small, min_blob_px=3000 // (k * k))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def _cloth_inlier(bgr: np.ndarray, m: np.ndarray, cut: float = 3.0) -> np.ndarray:
    """Keep pixels whose LAB colour (a*, b*) fits the shirt's own colour, learned from the shirt's interior.

    Painted nails or other small things touching the shirt are often attached to the shirt region,
    so they survive the blob filter; their colour still lies outside the shirt's distribution
    (measured: shirt a*,b* about (8, -4) with spread (2, 5); lavender nails fall beyond 3 sigma).
    """
    hard = (m > 0.5).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(hard)
    if n <= 1:
        return np.ones(m.shape, np.float32)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    core = cv2.erode((cc == big).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    if core.sum() < 2000:
        return np.ones(m.shape, np.float32)
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[..., 1:]
    mu = ab[core].mean(0)
    cov = np.cov(ab[core].T) + np.eye(2) * 2.0
    d = ab - mu
    dist = np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d), 0))
    keep = np.clip((cut + 0.5 - dist), 0.0, 1.0)
    # Out-of-focus lavender nails sit inside the wide a*b* spread of a shaded shirt, but they are both
    # brighter than the shirt and bluer (measured: nails L* 90..106, b* 110..117; shirt L* 25..65, b* 122..141).
    L_hi = np.percentile(lab[..., 0][core], 90)
    bright_blue = np.clip((lab[..., 0] - L_hi) / 10.0, 0, 1) * np.clip((mu[1] - 6.0 - lab[..., 2]) / 4.0, 0, 1)
    bright_blue = cv2.GaussianBlur(cv2.dilate(bright_blue.astype(np.float32), np.ones((11, 11), np.uint8)), (0, 0), 2)
    # Deep folds are nearly colourless, so their a*b* falls outside the shirt model: keep dark pixels,
    # otherwise the folds stay unrecoloured and read as black streaks in a red shirt.
    dark = np.clip((70.0 - lab[..., 0]) / 20.0, 0, 1)
    keep = np.maximum(keep, dark)
    return (keep * (1.0 - bright_blue)).astype(np.float32)


def _drop_small_blobs(m: np.ndarray, rel: float = 0.05, min_px: int = 3000) -> np.ndarray:
    """Remove isolated patches (e.g. painted nails, fingertips) far smaller than the main shirt area."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8), connectivity=8)
    if n <= 1:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = 1 + np.flatnonzero(areas >= max(min_px, rel * areas.max()))
    keep = np.isin(labels, keep_ids).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))  # keep the soft fringe around kept regions
    return m * keep


def _not_skin_probability(bgr: np.ndarray, skin_sel: np.ndarray, cloth_sel: np.ndarray) -> np.ndarray:
    """P(cloth | colour) from two diagonal Gaussians in LAB fitted on this frame, smoothed spatially.

    The cloth model uses only the half of the clothes pixels that are least yellow (lowest b*),
    so skin wrongly labelled as clothes does not leak into it.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 2.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    feats = lab[..., :3]
    if skin_sel.sum() < 500 or cloth_sel.sum() < 500:
        return np.ones(bgr.shape[:2], np.float32)
    cloth_px = feats[cloth_sel]
    cloth_px = cloth_px[cloth_px[:, 2] <= np.median(cloth_px[:, 2])]
    skin_px = feats[skin_sel]

    def loglik(px):
        mu, var = px.mean(0), px.var(0) + np.array([60.0, 4.0, 4.0])  # floors: lightness varies with shading
        w = np.array([0.15, 1.0, 1.0])                                  # judge mostly on colour, not brightness
        return -0.5 * (w * ((feats - mu) ** 2 / var + np.log(var))).sum(-1)

    llr = np.clip(loglik(cloth_px) - loglik(skin_px), -20, 20)
    prob = 1.0 / (1.0 + np.exp(-llr))
    return cv2.GaussianBlur(prob.astype(np.float32), (0, 0), 4.0)


def grow_shirt_edge(bgr: np.ndarray, mask: np.ndarray, px: int = 9, tol_b: float = 3.0,
                    max_l: float = 80.0) -> np.ndarray:
    """Close the thin original-colour fringe a tracked mask leaves at the shirt's (often blurred) edge.

    The mask grows by up to px // 2 pixels, but only into pixels that look like this frame's shirt:
    OpenCV LAB b* within tol_b of the median b* of the shirt itself (the shirt is cooler than skin and
    beard) and L <= max_l of 255 (dark). Returns the grown 0..1 mask.
    """
    core = (mask > 0.5).astype(np.uint8)
    if core.sum() < 100:
        return mask
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    shirt_b = float(np.median(lab[..., 2][core > 0]))
    ring = cv2.dilate(core, np.ones((px, px), np.uint8)).astype(bool) & ~core.astype(bool)
    fabric = ring & (lab[..., 2] <= shirt_b + tol_b) & (lab[..., 0] <= max_l)
    grown = np.maximum(mask, fabric.astype(np.float32))
    # Soft colour matte across the blurred edge: a pixel there is a mix of shirt and what lies beyond it
    # (skin, hair). Its share of shirt is read from b*: t = (beyond_b - b) / (beyond_b - shirt_b), where
    # beyond_b is the local b* of the pixels just outside the ring (normalised convolution).
    k2 = 2 * px + 1
    hard = (grown > 0.5).astype(np.uint8)
    wide = cv2.dilate(hard, np.ones((k2, k2), np.uint8)).astype(bool)
    near = cv2.dilate(hard, np.ones((px, px), np.uint8)).astype(bool)
    outer = (wide & ~near).astype(np.float32)
    if outer.sum() > 50:
        b = lab[..., 2]
        sg = float(px)
        beyond = cv2.GaussianBlur(b * outer, (0, 0), sg) / np.maximum(cv2.GaussianBlur(outer, (0, 0), sg), 1e-4)
        span = beyond - shirt_b
        t = np.clip((beyond - b) / np.maximum(span, 1e-3), 0, 1) * (span > 4)
        # Beyond dark hair or shadow (b* near the shirt's), read the share from coolness instead:
        # neutral is 128, the shirt is cooler.
        cool = np.clip((128.0 - b) / max(128.0 - shirt_b, 1e-3), 0, 1) * (shirt_b < 124)
        t = np.maximum(t, cool)
        band = near & ~hard.astype(bool)
        grown = np.where(band, np.maximum(grown, t.astype(np.float32)), grown)
    return grown


def recolor_shirt(bgr: np.ndarray, mask: np.ndarray, target_hsv: tuple[float, float, float],
                  brightness_gain: float = 1.6, saturation_scale: float = 1.0) -> np.ndarray:
    """Recolour pixels by mask (0..1) to target hue/saturation, keeping the shading.

    saturation_scale < 1 tones the colour down so the shirt reads as fabric, not paint.
    """
    hsv = _hsv_full(bgr)
    h, s, _ = target_hsv
    new = hsv.copy()
    new[..., 0] = h
    # Deep shadows stay less saturated so they do not turn neon.
    new[..., 1] = s * saturation_scale * np.clip(hsv[..., 2] / 60.0, 0.35, 1.0)
    new[..., 2] = np.clip(hsv[..., 2] * brightness_gain + 15, 0, 255)
    out = cv2.cvtColor(new.astype(np.uint8), cv2.COLOR_HSV2BGR_FULL).astype(np.float32)
    m = mask[..., None]
    return np.clip(out * m + bgr.astype(np.float32) * (1 - m), 0, 255).astype(np.uint8)


def grey_hair(bgr: np.ndarray, mask: np.ndarray, amount: np.ndarray, grey_level: float = 150.0) -> np.ndarray:
    """Salt-and-pepper greying. amount (0..1, per pixel) sets how grey each region gets."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    detail = L - cv2.GaussianBlur(L, (0, 0), 2.0)                 # strand texture
    strands = np.clip(0.5 + detail / 12.0, 0, 1)                  # brighter strands go greyer
    a = np.clip(amount * mask * (0.45 + 0.9 * strands), 0, 1)
    lab[..., 0] = L + a * (grey_level - L) * 0.75
    lab[..., 1] = lab[..., 1] + a * (128 - lab[..., 1])
    lab[..., 2] = lab[..., 2] + a * (128 - lab[..., 2])
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.where((a > 0)[..., None], out, bgr)  # untouched pixels stay bit-identical


def brown_hair(bgr: np.ndarray, mask: np.ndarray, grey: np.ndarray | None = None, strength: float = 0.7,
               target_ab: tuple[float, float] = (134.0, 142.0), lift: float = 10.0) -> np.ndarray:
    """Tint black hair to the reference's dark brown, keeping its strand texture.

    OpenCV LAB: a*, b* move towards target_ab (dark warm brown) and L* is lifted by up to lift, both weighted by
    how dark the pixel is (black hair changes most, grey strands least) and by strength x mask x (1 - grey),
    so the salt-and-pepper sides stay grey.
    """
    a = np.clip(mask, 0, 1) * strength
    if grey is not None:
        a = a * (1.0 - np.clip(grey, 0, 1))
    if not (a > 0.003).any():
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dark = np.clip((140.0 - lab[..., 0]) / 100.0, 0, 1)
    wgt = a * dark
    lab[..., 0] += wgt * lift
    lab[..., 1] += wgt * (target_ab[0] - lab[..., 1])
    lab[..., 2] += wgt * (target_ab[1] - lab[..., 2])
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.where((wgt > 0.003)[..., None], out, bgr)


def fair_skin(bgr: np.ndarray, p: np.ndarray, target_faces: list, gain: float,
              extra: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Lighten the swapped person's skin (face, ears, neck) so the skin tone reads fairer, keeping the shading.

    Region: the SegFormer "face" region (face, ears and neck in this model's labels) restricted to the
    connected component(s) that overlap the target person's face boxes, so nobody else's skin changes.
    extra (0..1, optional): skin the parser misses (a shaved cheek reads as background), added to the region.
    Curve: L' = L g / (1 + (g - 1) L / 255), a smooth curve that multiplies dark and mid tones by about g
    while 255 stays 255: shadows stay shadows, highlights do not clip. Chroma (a*, b*) is unchanged.
    """
    h, w = bgr.shape[:2]
    face = (p[FACE] > 0.5).astype(np.uint8)
    n, cc = cv2.connectedComponents(face, connectivity=8)
    keep = np.zeros((h, w), bool)
    fw = 0.0
    for f in target_faces:
        x0, y0, x1, y1 = [int(v) for v in f.bbox]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        ids = np.unique(cc[y0:y1, x0:x1])
        ids = ids[ids > 0]
        if len(ids):
            keep |= np.isin(cc, ids)
        fw = max(fw, float(x1 - x0))
    if extra is not None:
        keep |= extra > 0.5
    if not keep.any():
        return bgr, np.zeros((h, w), np.float32)
    m = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), max(1.5, 0.02 * fw))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    Lf = L * gain / (1.0 + (gain - 1.0) * L / 255.0)
    lab[..., 0] = L + m * (Lf - L)
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.where((m > 0.003)[..., None], out, bgr), m


class AppearanceEditor:
    def __init__(self, models_dir: Path, model_dir: str = "segformer_b2_clothes", input_size: int = 768,
                 shirt: bool = True, hair: bool = True, hair_amount: float = 0.15, temple_amount: float = 0.65,
                 brightness_gain: float = 1.5, saturation_scale: float = 1.0, skin_gain: float = 1.0,
                 mask_smoothing: float = 0.5, shirt_mask_dir: Path | str | None = None,
                 beard_mask_dir: Path | str | None = None,
                 skin_mask_dir: Path | str | None = None,
                 device: str | None = None):
        import torch
        from transformers import AutoModelForSemanticSegmentation

        path = Path(models_dir) / model_dir
        if not path.exists():
            raise FileNotFoundError(f"segmentation model not found: {path}")
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = AutoModelForSemanticSegmentation.from_pretrained(str(path)).to(self.device).eval()
        self.input_size = input_size
        self.shirt, self.hair = shirt, hair
        self.hair_amount, self.temple_amount = hair_amount, temple_amount
        self.hair_brown = 0.0                 # dark brown tint of the hair (0 = off); set from config
        self.brightness_gain = brightness_gain
        self.saturation_scale = saturation_scale
        self.skin_gain = skin_gain
        self.mask_smoothing = mask_smoothing
        # Optional per-frame shirt masks tracked through each shot (tools/track_masks.py, SAM 2): one
        # 8-bit PNG per frame, 000000.png ... . When set, they replace the colour-rule shirt mask.
        self.shirt_mask_dir = Path(shirt_mask_dir) if shirt_mask_dir else None
        # Optional per-frame masks of beard / cheek seen where no face can be detected (back views); the
        # beard there is reduced without landmarks (swap.mesh_warp.reduce_beard_in_mask).
        self.beard_mask_dir = Path(beard_mask_dir) if beard_mask_dir else None
        self.skin_mask_dir = Path(skin_mask_dir) if skin_mask_dir else None   # his own skin: beard colour target
        self.earring_mask_dir = None          # tracked earring masks (no landmarks there); set from config
        self.hair_mask_dir = None             # tracked masks of his hair where no face map exists; set from config
        self.target_shirt_hsv: tuple[float, float, float] | None = None
        self._prev: dict[str, np.ndarray] = {}
        self._prev_small: np.ndarray | None = None

    def probabilities(self, bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = bgr.shape[:2]
        s = self.input_size / max(h, w)
        x = cv2.resize(bgr, (max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)))[..., ::-1] / 255.0
        x = torch.tensor(((x - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(pixel_values=x).logits
            p = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False).softmax(1)
        return p[0].cpu().numpy()

    def set_reference(self, reference_bgr: np.ndarray) -> dict:
        """Measure the reference person's shirt colour (median HSV of confident shirt pixels)."""
        p = self.probabilities(reference_bgr)
        px = _hsv_full(reference_bgr)[p[UPPER_CLOTHES] > 0.8]
        if len(px) < 500:
            raise ValueError("no shirt found in the reference image")
        h = px[:, 0] * (2 * np.pi / 256)
        hue = (np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())) % 360) * 256 / 360  # circular mean
        self.target_shirt_hsv = (float(hue), float(np.median(px[:, 1])), float(np.median(px[:, 2])))
        return {"shirt_hsv_0_255": [round(v, 1) for v in self.target_shirt_hsv], "shirt_pixels": int(len(px))}

    def _smooth(self, key: str, m: np.ndarray, cut: bool) -> np.ndarray:
        prev = self._prev.get(key)
        if prev is not None and not cut and prev.shape == m.shape:
            m = self.mask_smoothing * prev + (1 - self.mask_smoothing) * m
        self._prev[key] = m
        return m

    def tracked_shirt_mask(self, index: int, shape: tuple[int, int], folder: Path | None = None) -> np.ndarray | None:
        folder = self.shirt_mask_dir if folder is None else folder
        if folder is None:
            return None
        m = cv2.imread(str(folder / f"{index:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return None
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return m.astype(np.float32) / 255.0

    def apply(self, bgr: np.ndarray, target_faces: list, probs: np.ndarray | None = None,
              face_maps: list | None = None, index: int | None = None,
              exclude: np.ndarray | None = None) -> np.ndarray:
        """Edit one frame. target_faces: faces (bbox, landmarks) of the swapped person in this frame.

        face_maps (optional, facial object maps of that person): the hair mask then comes from the person's own
        hair object, greying is weighted by each hair pixel's 3D position on the head (temples and sides), and
        the person's mapped skin (neck, jaw, cheeks) is protected from the shirt recolour.
        exclude (optional, 0..1): the swapped lower face; where it is over 0.5 the shirt is never recoloured
        (a motion-blurred beard can overlap the collar in the tracked shirt mask).
        """
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 114)).astype(np.float32)
        cut = self._prev_small is None or float(np.abs(small - self._prev_small).mean()) > 25
        self._prev_small = small
        p = self.probabilities(bgr) if probs is None else probs
        out = bgr
        if self.skin_gain != 1.0 and target_faces:
            out, _ = fair_skin(out, p, target_faces, self.skin_gain, extra=exclude)
        if self.beard_mask_dir is not None and index is not None:
            bm = self.tracked_shirt_mask(index, bgr.shape[:2], self.beard_mask_dir)
            if bm is not None and bm.max() > 0.5:
                from ..swap.mesh_warp import beard_to_skin, reduce_beard_in_mask

                sk = self.tracked_shirt_mask(index, bgr.shape[:2], self.skin_mask_dir) if self.skin_mask_dir else None
                skin = (sk > 0.5) & (bm < 0.2) if sk is not None else None
                if skin is not None and skin.sum() > 500:
                    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
                    target = np.median(lab[skin], axis=0).astype(np.float32)
                    # Ear and neck sit partly in shadow: the cheek's lightness target is their 65th percentile.
                    target[0] = np.percentile(lab[skin][:, 0], 65)
                    out = beard_to_skin(out, bm, target)
                else:
                    out = reduce_beard_in_mask(out, bm)
        tracked = self.tracked_shirt_mask(index, bgr.shape[:2]) if index is not None else None
        if self.shirt and self.target_shirt_hsv is not None and tracked is not None:
            # Tracked masks are already temporally consistent and exclude skin: recolour them directly.
            tracked = grow_shirt_edge(bgr, tracked)
            if exclude is not None:
                tracked = tracked * (1.0 - cv2.GaussianBlur((exclude > 0.5).astype(np.float32), (0, 0), 2.0))
            out = recolor_shirt(out, cv2.GaussianBlur(tracked, (0, 0), 1.0), self.target_shirt_hsv,
                                self.brightness_gain, self.saturation_scale)
        elif self.shirt and self.target_shirt_hsv is not None:
            sm = shirt_mask_fast(p, bgr)
            for fm in face_maps or []:
                for name in ("neck", "chin_jaw", "jawline", "right_cheek", "left_cheek"):
                    if name in fm.masks:
                        sm = sm * ~fm.masks[name]
            m = cv2.GaussianBlur(self._smooth("shirt", sm, cut), (0, 0), 1.2)
            out = recolor_shirt(out, m, self.target_shirt_hsv, self.brightness_gain, self.saturation_scale)
        tracked_hair = None
        if self.hair and self.hair_mask_dir is not None and index is not None:
            tracked_hair = self.tracked_shirt_mask(index, bgr.shape[:2], self.hair_mask_dir)
            if tracked_hair is not None and (tracked_hair > 0.5).sum() < 500:
                tracked_hair = None
        if tracked_hair is not None:
            # Tracked hair (shots where his face is turned away or turning fast): greying grows towards the
            # lower part of the hair (sides and nape), like the reference's salt-and-pepper back and sides.
            ys = np.nonzero(tracked_hair > 0.5)[0]
            top, bottom = float(ys.min()), float(ys.max())
            yy = np.arange(bgr.shape[0], dtype=np.float32)[:, None]
            low = np.clip((yy - top) / max(1.0, bottom - top), 0, 1)
            amount = (self.hair_amount + (self.temple_amount - self.hair_amount) * low) * np.ones_like(tracked_hair)
            m = cv2.GaussianBlur(tracked_hair, (0, 0), 1.5)
            out = grey_hair(out, m, amount)
            if self.hair_brown > 0:
                out = brown_hair(out, m, amount, self.hair_brown)
        elif self.hair and face_maps:
            m = np.zeros(bgr.shape[:2], np.float32)
            amount = np.zeros(bgr.shape[:2], np.float32)
            for fm in face_maps:
                hm = fm.masks.get("hair")
                if hm is None or not hm.any():
                    continue
                m = np.maximum(m, hm.astype(np.float32))
                amount = np.maximum(amount, self._temple_amount_3d(fm, hm))
            m = self._smooth("hair", m, cut)
            amount = cv2.GaussianBlur(amount, (0, 0), 6)
            out = grey_hair(out, cv2.GaussianBlur(m, (0, 0), 1.5), amount)
            if self.hair_brown > 0:
                out = brown_hair(out, cv2.GaussianBlur(m, (0, 0), 1.5), amount, self.hair_brown)
        elif self.hair and target_faces:
            h, w = bgr.shape[:2]
            region = np.zeros((h, w), np.float32)
            amount = np.zeros((h, w), np.float32)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            for f in target_faces:
                x0, y0, x1, y1 = f.bbox
                fw, fh = x1 - x0, y1 - y0
                eye_y = float(np.mean(f.landmarks[:2, 1]))
                cx = (x0 + x1) / 2
                box = (xx > x0 - 0.45 * fw) & (xx < x1 + 0.45 * fw) & (yy > y0 - 0.8 * fh) & (yy < eye_y + 0.05 * fh)
                region = np.maximum(region, box.astype(np.float32))
                side = np.clip(np.abs(xx - cx) / (0.5 * fw) - 0.55, 0, 1)          # 0 at centre, 1 at temples
                amount = np.maximum(amount, box * (self.hair_amount + (self.temple_amount - self.hair_amount) * side))
            region = cv2.GaussianBlur(region, (0, 0), 15)
            m = self._smooth("hair", p[HAIR], cut) * region
            out = grey_hair(out, cv2.GaussianBlur(m, (0, 0), 1.0), amount)
            if self.hair_brown > 0:
                out = brown_hair(out, cv2.GaussianBlur(m, (0, 0), 1.0), amount, self.hair_brown)
        else:
            self._prev.pop("hair", None)
        if self.earring_mask_dir is not None and index is not None:
            em = self.tracked_shirt_mask(index, bgr.shape[:2], self.earring_mask_dir)
            if em is not None and 0 < (em > 0.5).sum() < 5000:
                # Tracked earring (shots with no landmarks): grown 4 px and filled from the skin around it.
                mk = cv2.dilate((em > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                out = cv2.inpaint(out, mk, 6, cv2.INPAINT_TELEA)
        return out

    def _temple_amount_3d(self, fm, hair_mask: np.ndarray) -> np.ndarray:
        """Greying amount per hair pixel from its 3D position on the head (skull model of the face map).

        Sides and temples (|x| beyond 40 mm from the midline, below the crown, above the ears) get
        temple_amount; the top gets hair_amount. Pose-independent because it uses the head frame.
        """
        from custom_frontier_model.spatial_intelligence import reconstruction as rc

        ys, xs = np.nonzero(hair_mask)
        amount = np.zeros(hair_mask.shape, np.float32)
        if len(xs) == 0:
            return amount
        fr = fm.frame
        p0 = fr.to_head(np.stack([xs + 0.5, ys + 0.5, np.zeros(len(xs))], 1))
        d = fr.axes @ np.array([0.0, 0.0, 1.0])
        c, r = rc.skull(fr)
        pts, _, _ = rc.ray_ellipsoid(p0, np.broadcast_to(d, p0.shape), c, r)
        side = np.clip((np.abs(pts[:, 0]) - 40.0) / 30.0, 0, 1)
        band = np.clip((pts[:, 1] + 100.0) / 25.0, 0, 1) * np.clip((30.0 - pts[:, 1]) / 15.0, 0, 1)
        amount[ys, xs] = self.hair_amount + (self.temple_amount - self.hair_amount) * side * band
        return amount
