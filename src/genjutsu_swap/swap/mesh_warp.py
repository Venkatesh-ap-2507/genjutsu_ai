"""Model-free face swap: the reference photo's own pixels, moved onto the target face by geometry.

No generative network. Per frame:
1. Mesh. The 68 3D landmarks of the target face (insightface 1k3d68, used only to *measure* the face)
   plus a forehead band above the brows give a fixed triangle mesh (topology68 + 9 quads). The same
   mesh on the reference photo gives, for every target triangle, an affine map back into the photo.
2. Visibility. Triangles are drawn far-to-near (mean landmark depth, painter's algorithm); triangles
   whose winding flips relative to the reference face away from the camera and are skipped.
3. Resampling. One dense map (target pixel -> photo pixel) is built from the per-triangle affine
   maps and the photo is sampled with bicubic interpolation, so the detail is the photo's detail:
   the result is as sharp as the photo allows, not limited to a 128 px network output.
4. Relighting. Lighting comes from the frame, identity from the photo:
   L* is multiplied by the ratio of low-pass shading (frame / warped photo); a*, b* are shifted by the
   low-pass colour difference. Low-pass filters are mask-normalised so the background does not bleed in.
5. Expression. Because the mesh follows the target's landmarks, mouth, eyes and brows move with the
   actor. The inner mouth (teeth, tongue) is kept from the frame, so speech stays the actor's.
6. Blending. A feathered mask of the drawn mesh, faded at the forehead edge.
"""

from __future__ import annotations

import cv2
import numpy as np

from custom_frontier_model.spatial_intelligence.topology68 import TRIANGLES_68

INNER_MOUTH = set(range(60, 68))
BROWS = list(range(17, 27))           # right brow 17..21, left brow 22..26
FOREHEAD = list(range(68, 78))        # extra points, one above each brow point
JAW = list(range(2, 15))              # jaw points that get a band of clean skin below them
UNDER_JAW = list(range(78, 78 + len(JAW)))


def _with_forehead(lm: np.ndarray, height: float, jaw_band: float = 0.07) -> np.ndarray:
    """Append 10 forehead points (each brow point moved 'up the face' by height x nasion-to-chin length)
    and 13 under-jaw points (jaw points moved down by jaw_band x that length), which cover a beard
    below the jawline with the reference's own skin."""
    lm = np.asarray(lm, float)
    up = lm[27] - lm[8]                                   # chin -> nasion, in 3D (pose-aware)
    up = up / (np.linalg.norm(up) + 1e-9)
    length = np.linalg.norm(lm[27] - lm[8])
    extra = lm[BROWS] + up * height * length
    below = lm[JAW] - up * jaw_band * length
    return np.vstack([lm, extra, below])


def build_triangles() -> np.ndarray:
    tris = [t for t in TRIANGLES_68 if not set(t) <= INNER_MOUTH]       # leave the mouth opening as a hole
    for a in range(len(BROWS) - 1):                                      # forehead band, brow i..i+1
        b0, b1 = BROWS[a], BROWS[a + 1]
        f0, f1 = FOREHEAD[a], FOREHEAD[a + 1]
        tris += [[b0, b1, f1], [b0, f1, f0]]
    for a in range(len(JAW) - 1):                                        # under-jaw band
        j0, j1 = JAW[a], JAW[a + 1]
        u0, u1 = UNDER_JAW[a], UNDER_JAW[a + 1]
        tris += [[j0, u1, j1], [j0, u0, u1]]
    return np.asarray(tris, int)


TRIANGLES = build_triangles()
FOREHEAD_TRIS = np.array([any(68 <= v < 78 for v in t) for t in TRIANGLES])
JAW_TRIS = np.array([any(v >= 78 for v in t) for t in TRIANGLES])


def _signed_area(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = p[tris[:, 0], :2], p[tris[:, 1], :2], p[tris[:, 2], :2]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _masked_blur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass of x using only pixels where m > 0 (normalised convolution)."""
    num = cv2.GaussianBlur(x * m[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)[..., None]
    return num / np.maximum(den, 1e-4)


def reduce_beard_in_mask(frame: np.ndarray, mask: np.ndarray, hair: float = 0.85, lift: float = 0.4,
                         color: float = 0.5, scale_px: float = 6.0, target_lab: np.ndarray | None = None,
                         bright_hair: float = 0.0) -> np.ndarray:
    """Landmark-free beard reduction inside a given mask (e.g. a cheek seen from behind, tracked by SAM 2).

    Same maths as MeshWarpSwapper.shave without a face mesh: the dark fine detail (hairs, below
    scale_px) is reduced by hair; the coarse lightness is lifted by lift towards the expected skin, taken
    as the 75th percentile of the masked area's coarse lightness (its lit skin); a*, b* move by color
    towards the mean colour of that brighter skin. Bright, bluish pixels (light-blue clothing caught by the
    mask) are left alone. target_lab (OpenCV LAB, optional) gives the skin to aim for instead, e.g. the
    already-shaved skin next to the mask; bright_hair also reduces bright fine detail (backlit stubble).
    """
    m = np.clip(mask.astype(np.float32), 0, 1)
    if m.max() < 0.5:
        return frame
    ys, xs = np.nonzero(m > 0.02)
    pad = int(4 * scale_px) + 8
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, frame.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, frame.shape[1])
    tgt = frame[y0:y1, x0:x1]
    mm = m[y0:y1, x0:x1]
    lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    gown = (lab[..., 2] < 126) & (L > 140)
    mm = mm * cv2.GaussianBlur((~gown).astype(np.float32), (0, 0), 2.0)
    sel = mm > 0.5
    if sel.sum() < 200:
        return frame
    mean = cv2.GaussianBlur(L, (0, 0), scale_px)
    fine = L - mean
    fine = np.where(fine < 0, fine * (1.0 - hair), fine * (1.0 - bright_hair))
    coarse = cv2.GaussianBlur(L, (0, 0), 4 * scale_px)
    if target_lab is not None:
        target_L, target_ab = float(target_lab[0]), np.asarray(target_lab[1:], np.float32)
    else:
        target_L = float(np.percentile(coarse[sel], 75))
        bright = sel & (coarse >= target_L)
        target_ab = lab[..., 1:][bright].mean(0) if bright.sum() > 50 else lab[..., 1:][sel].mean(0)
    new = lab.copy()
    new[..., 0] = mean + np.maximum(0.0, target_L - coarse) * lift + fine
    new[..., 1:] = lab[..., 1:] * (1 - color) + target_ab * color
    soft = cv2.GaussianBlur(mm, (0, 0), 1.5)[..., None]
    out_lab = lab + soft * (new - lab)
    out = frame.copy()
    done = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out[y0:y1, x0:x1] = np.where(soft > 0.003, done, tgt)
    return out


def beard_to_skin(frame: np.ndarray, mask: np.ndarray, skin_lab: np.ndarray, hair: float = 0.9,
                  clumps: float = 0.85, amount: float = 1.0, scale_px: float = 4.0,
                  broad_scale: float = 10.0, bright_hair: float = 0.85, shading: float = 0.6) -> np.ndarray:
    """Turn a beard seen from the side or behind into the person's own skin, keeping the cheek's shading.

    skin_lab (OpenCV LAB): the median of the person's visible skin in the same frame (ear, neck), so the
    colour and brightness match his real skin under this light. Inside the mask, L* is split into:
    broad shading (normalised convolution over the mask, broad_scale x scale_px; the light falling across
    the cheek; its variation around the mean is kept by shading, 0.6), clumps (between scale_px and broad; patches of beard) and fine detail (below scale_px;
    single hairs). The broad shading is shifted as a whole so its mean meets the skin's L*, clumps are
    reduced by clumps, dark fine detail by hair and bright fine detail (grey stubble catching the light) by
    bright_hair. a*, b* are first smoothed (scale_px x 2, so grey hairs lose their own colour and only the
    cheek's broad tint stays) and then shifted as a whole to the skin's colour.
    A uniform shift keeps the cheek's light and shape, so the area never turns into a flat patch. A backlit
    ear is redder than skin, so the target a* is capped at b* + 2.
    Light-blue clothing caught by the mask (bright, b* < 126) is left alone. amount blends the result.
    """
    m = np.clip(mask.astype(np.float32), 0, 1)
    if m.max() < 0.5:
        return frame
    ys, xs = np.nonzero(m > 0.02)
    pad = int(3 * broad_scale * scale_px) + 8
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, frame.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, frame.shape[1])
    tgt = frame[y0:y1, x0:x1]
    mm = m[y0:y1, x0:x1]
    lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    gown = (lab[..., 2] < 126) & (L > 140)
    mm = mm * cv2.GaussianBlur((~gown).astype(np.float32), (0, 0), 2.0)
    sel = mm > 0.5
    if sel.sum() < 200:
        return frame
    w = sel.astype(np.float32)
    sb = broad_scale * scale_px
    den = np.maximum(cv2.GaussianBlur(w, (0, 0), sb), 1e-4)
    broad = cv2.GaussianBlur(L * w, (0, 0), sb) / den
    mean = cv2.GaussianBlur(L, (0, 0), scale_px)
    fine = L - mean
    fine = np.where(fine < 0, fine * (1.0 - hair), fine * (1.0 - bright_hair))
    mid = (mean - broad) * (1.0 - clumps)
    bmean = float(broad[sel].mean())
    shift_L = float(skin_lab[0]) - bmean
    new = lab.copy()
    # The beard's own darkness is part of the broad shading too: only `shading` of the variation is kept, so
    # the lower cheek does not stay as a dark shade where the beard was thickest.
    new[..., 0] = bmean + (broad - bmean) * shading + shift_L + mid + fine
    ab_mean = lab[..., 1:][sel].mean(0)
    skin_ab = np.asarray(skin_lab[1:], np.float32).copy()
    skin_ab[0] = min(skin_ab[0], skin_ab[1] + 2.0)    # a backlit ear is redder than a cheek: cap a* at b* + 2
    ab_smooth = cv2.GaussianBlur(lab[..., 1:], (0, 0), 2.0 * scale_px)
    new[..., 1:] = ab_smooth + (skin_ab - ab_mean)
    soft = cv2.GaussianBlur(mm, (0, 0), 1.5)[..., None] * amount
    out_lab = lab + soft * (new - lab)
    out = frame.copy()
    done = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out[y0:y1, x0:x1] = np.where(soft > 0.003, done, tgt)
    return out


class MeshWarpSwapper:
    """Pastes the reference photo's face onto target faces using only geometry and colour maths."""

    def __init__(self, forehead_height: float = 0.28, shading_sigma: float = 0.25, color_strength: float = 0.8,
                 feather: float = 0.035, max_shading_ratio: float = 2.5):
        self.forehead_height = forehead_height
        self.shading_sigma = shading_sigma        # x face width: larger keeps more of the photo's own shading
        self.color_strength = color_strength      # 1 = skin colour fully from the frame's light, 0 = photo's colour
        self.feather = feather                    # x face width
        self.max_shading_ratio = max_shading_ratio
        self.ref: np.ndarray | None = None
        self.ref_pts: np.ndarray | None = None
        self.ref_area: np.ndarray | None = None

    def set_reference(self, image: np.ndarray, lm68: np.ndarray) -> None:
        self.ref = image
        self.ref_pts = _with_forehead(lm68, self.forehead_height)
        self.ref_area = _signed_area(self.ref_pts, TRIANGLES)

    def _warp(self, frame: np.ndarray, lm68: np.ndarray) -> dict | None:
        """Geometry shared by swap() and add_detail(): the photo warped onto the face, and its mask."""
        if self.ref is None:
            raise ValueError("call set_reference first")
        h, w = frame.shape[:2]
        pts = _with_forehead(lm68, self.forehead_height)

        # Work in a padded box around the face.
        x0, y0 = np.floor(pts[:, :2].min(0)).astype(int) - 8
        x1, y1 = np.ceil(pts[:, :2].max(0)).astype(int) + 8
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        bw, bh = x1 - x0, y1 - y0
        local = pts[:, :2] - [x0, y0]
        face_w = float(np.linalg.norm(lm68[16, :2] - lm68[0, :2]))

        # Visibility: same winding as in the (frontal) reference = facing the camera.
        area = _signed_area(pts, TRIANGLES)
        visible = (np.sign(area) == np.sign(self.ref_area)) & (np.abs(area) > 0.5)
        depth = pts[TRIANGLES, 2].mean(1)
        order = [i for i in np.argsort(-depth) if visible[i]]          # far first, near overwrite

        tri_id = np.full((bh, bw), -1, np.int32)
        for i in order:
            cv2.fillConvexPoly(tri_id, np.round(local[TRIANGLES[i]] * 16).astype(np.int32), int(i),
                               lineType=cv2.LINE_8, shift=4)
        inside = tri_id >= 0
        if inside.sum() < 50:
            return None

        # Per-triangle affine: target (local) -> reference photo.
        A = np.zeros((len(TRIANGLES), 2, 3), np.float32)
        for i in order:
            A[i] = cv2.getAffineTransform(local[TRIANGLES[i]].astype(np.float32),
                                          self.ref_pts[TRIANGLES[i], :2].astype(np.float32))
        yy, xx = np.nonzero(inside)
        M = A[tri_id[yy, xx]]
        map_x = np.zeros((bh, bw), np.float32)
        map_y = np.zeros((bh, bw), np.float32)
        map_x[yy, xx] = M[:, 0, 0] * xx + M[:, 0, 1] * yy + M[:, 0, 2]
        map_y[yy, xx] = M[:, 1, 0] * xx + M[:, 1, 1] * yy + M[:, 1, 2]
        warped = cv2.remap(self.ref, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # Mask: drawn mesh, feathered; the forehead band fades out towards its top edge.
        m = inside.astype(np.float32)
        fore = np.isin(tri_id, np.flatnonzero(FOREHEAD_TRIS))
        if fore.any():
            # distance below the forehead's top edge, normalised: 1 at the brows, 0 at the top
            top = np.zeros((bh, bw), np.uint8)
            cv2.fillConvexPoly(top, np.round(local[[17, 26, 77, 68]]).astype(np.int32), 1)
            dist = cv2.distanceTransform(1 - top, cv2.DIST_L2, 3)   # 0 inside band
            band_h = max(1.0, self.forehead_height * float(np.linalg.norm(lm68[27, :2] - lm68[8, :2])))
            brow_line = np.zeros((bh, bw), np.uint8)
            cv2.polylines(brow_line, [np.round(local[BROWS]).astype(np.int32)], False, 1, 2)
            d_brow = cv2.distanceTransform(1 - brow_line, cv2.DIST_L2, 3)
            m[fore] *= np.clip(1.0 - d_brow[fore] / band_h, 0, 1) ** 0.7
            del dist
        jaw = np.isin(tri_id, np.flatnonzero(JAW_TRIS))
        if jaw.any():   # fade the under-jaw band out towards the neck
            jaw_line = np.zeros((bh, bw), np.uint8)
            cv2.polylines(jaw_line, [np.round(local[JAW]).astype(np.int32)], False, 1, 2)
            d_jaw = cv2.distanceTransform(1 - jaw_line, cv2.DIST_L2, 3)
            band_j = max(1.0, 0.07 * float(np.linalg.norm(lm68[27, :2] - lm68[8, :2])))
            m[jaw] *= np.clip(1.0 - d_jaw[jaw] / band_j, 0, 1) ** 0.6
        k = max(3, int(face_w * self.feather) | 1)
        m = cv2.erode(m, np.ones((k, k), np.uint8))
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, face_w * self.feather * 0.6))
        m[~inside] = 0  # never take pixels outside the mesh
        return {"box": (x0, y0, x1, y1), "warped": warped, "mask": m, "inside": inside, "local": local,
                "face_w": face_w}

    def _shading(self, tgt: np.ndarray, warped: np.ndarray, core: np.ndarray, face_w: float):
        lab_w = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_t = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype(np.float32)
        sigma = max(2.0, self.shading_sigma * face_w)
        lw = _masked_blur(lab_w, core, sigma)
        lt = _masked_blur(lab_t, core, sigma)
        ratio = np.clip((lt[..., 0] + 4) / (lw[..., 0] + 4), 1 / self.max_shading_ratio, self.max_shading_ratio)
        return lab_w, lab_t, lw, lt, ratio

    def swap(self, frame: np.ndarray, lm68: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (output frame, blend mask 0..1) for one target face given its 68 3D landmarks."""
        h, w = frame.shape[:2]
        g = self._warp(frame, lm68)
        if g is None:
            return frame, np.zeros((h, w), np.float32)
        (x0, y0, x1, y1), warped, m, inside, face_w = g["box"], g["warped"], g["mask"], g["inside"], g["face_w"]

        # Relight: frame's low-frequency shading and colour, photo's detail.
        tgt = frame[y0:y1, x0:x1]
        core = (inside & (m > 0.5)).astype(np.float32)
        lab_w, lab_t, lw, lt, ratio = self._shading(tgt, warped, core, face_w)
        out_lab = lab_w.copy()
        out_lab[..., 0] = lab_w[..., 0] * ratio
        out_lab[..., 1:] = lab_w[..., 1:] + self.color_strength * (lt[..., 1:] - lw[..., 1:])
        face = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

        out = frame.copy()
        mm = m[..., None]
        out[y0:y1, x0:x1] = np.clip(face * mm + tgt * (1 - mm), 0, 255).astype(np.uint8)
        full = np.zeros((h, w), np.float32)
        full[y0:y1, x0:x1] = m
        return out, full

    def add_detail(self, frame: np.ndarray, lm68: np.ndarray, sigma: float = 0.008, strength: float = 1.0,
                   eye_weight: float = 0.35, lip_weight: float = 0.3, nose_weight: float = 1.0,
                   align_flow: bool = False,
                   max_flow: float = 0.06, sharpen: float = 0.0, skin_tone: float = 0.0,
                   skin_lightness: float = 0.35) -> np.ndarray:
        """Hybrid mode: sharpen an already swapped face with the reference photo's own fine detail.

        frame already carries a swapped face (shape and expression from the swap network). Only the
        photo's high-frequency lightness (L* minus its Gaussian low-pass at sigma x face width: pores,
        stubble, lashes, fine edges) is added, scaled by the frame's local shading. Coarser structure
        (the photo's smile lines, its lighting, its expression) is not transferred. Eyes and lips get a
        lower weight so the actor's gaze and lip shapes stay clean.
        """
        g = self._warp(frame, lm68)
        if g is None:
            return frame
        (x0, y0, x1, y1), warped, m, inside, local, face_w = (g["box"], g["warped"], g["mask"], g["inside"],
                                                              g["local"], g["face_w"])
        tgt = frame[y0:y1, x0:x1]
        core = (inside & (m > 0.5)).astype(np.float32)
        if align_flow:
            warped = self._flow_align(tgt, warped, core, face_w, max_flow)
        lab_w, lab_t, _, _, ratio = self._shading(tgt, warped, core, face_w)
        Lw = lab_w[..., 0]
        detail = Lw - cv2.GaussianBlur(Lw, (0, 0), max(0.8, sigma * face_w))

        weight = m.copy()
        reg = np.ones(m.shape, np.float32)
        for idx, wgt in ((list(range(36, 42)), eye_weight), (list(range(42, 48)), eye_weight),
                         (list(range(48, 60)), lip_weight), ([27, 31, 32, 33, 34, 35], nose_weight)):
            poly = np.zeros(m.shape, np.uint8)
            cv2.fillPoly(poly, [np.round(local[idx]).astype(np.int32)], 1)
            poly = cv2.dilate(poly, np.ones((max(3, int(0.04 * face_w)),) * 2, np.uint8))
            reg = np.where(poly > 0, np.minimum(reg, wgt), reg)
        weight *= cv2.GaussianBlur(reg, (0, 0), max(1.0, 0.02 * face_w))

        out_lab = lab_t.copy()
        base_L = lab_t[..., 0]
        if align_flow:
            # Aligned: replace the base's own detail band with the photo's, rather than adding on top.
            base_detail = base_L - cv2.GaussianBlur(base_L, (0, 0), max(0.8, sigma * face_w))
            base_L = base_L - weight * base_detail
        out_lab[..., 0] = base_L + strength * weight * detail * ratio
        if skin_tone > 0:
            # Move the face's average colour towards the photo's skin (measured on the unwarped-lighting photo
            # pixels), keeping the frame's shading pattern: a*, b* by skin_tone, L* by skin_tone x skin_lightness.
            sel = core > 0
            if sel.sum() > 100:
                d = lab_w[sel].mean(0) - out_lab[sel].mean(0)
                d[0] *= skin_lightness
                out_lab += skin_tone * m[..., None] * d
        if sharpen > 0:   # mild unsharp mask inside the face only
            L = out_lab[..., 0]
            out_lab[..., 0] = L + sharpen * m * (L - cv2.GaussianBlur(L, (0, 0), max(0.8, 0.004 * face_w)))
        out = frame.copy()
        out[y0:y1, x0:x1] = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        return out

    def shave(self, frame: np.ndarray, lm68: np.ndarray, hair: float = 0.7, lift: float = 0.6,
              color: float = 0.5, scale: float = 0.012, skin_sigma: float = 0.15, rim: float = 0.06,
              bright_hair: float = 0.5, clumps: float = 0.5,
              edge_lines: float = 0.9, jaw_edge: float = 1.6) -> tuple[np.ndarray, np.ndarray]:
        """Reduce a beard / stubble while keeping the face's own texture, sharpness, shape and lighting.

        Region: lower cheeks, moustache, chin (jaw points 1..15 closed by the nose base), a band under the
        jaw, and a zone around the nose base, chin and mouth (covers the far side in turned views). The
        inner mouth and lower lip are never changed. On L* (lightness), split at scale x face width into a
        local mean and a fine part:
        1. Fine part: hairs are dark fine detail, skin texture is both signs. Only the negative (dark) fine
           detail is reduced, by hair (0.7 = 70%); bright detail (skin highlights, pores' rims) is kept, so
           the area stays as sharp as the rest of the face.
        2. Local mean: a dense beard also darkens the area on a coarser scale. The gap between the
           expected skin lightness (measured on the frame's skin outside the beard, extended by normalised
           convolution, skin_sigma x face width) and the area's coarse lightness (0.06 x face width) is
           closed by lift (0.6), only where the area is darker than expected; real shadows stay partly.
        3. Colour: a*, b* move by color (0.5) towards the expected skin colour (beard is greyer).
        4. Silhouette rim: in turned views the far-side stubble sits outside the jaw landmarks. A band of
           rim x face width around the region, below the nose, joins it where a pixel is warm (LAB b* > 129)
           and darker than the expected skin: stubble, not the shirt (cool) or a bright wall.
        5. Backlit stubble: against a bright light, hairs are brighter than the skin (positive fine detail).
           In the moustache / chin zone and the rim, bright fine detail is reduced by bright_hair (0.5); on the
           cheeks by 0.6 x that, so light stubble specks fade while some skin texture stays.
        6. Clumps: dark patches of beard between the fine scale and 0.06 x face width are reduced by clumps
           (0.5), so no speckled, mottled stubble is left on the cheeks.
        7. Beard border: the old beard's outer edge leaves a thin dark line along the jaw and up the cheek,
           just outside the region. In a band of 0.12 x face width around the region (below the nose), thin
           dark warm lines are found with a morphological black-hat (closing minus image, kernel 0.07 x face
           width: broad shadows such as the natural neck shadow are not picked up) and lifted by edge_lines.
        The blend fades out before the working box's border, so no straight cut line appears.
        Returns (frame, region mask 0..1).
        """
        h, w = frame.shape[:2]
        empty = np.zeros((h, w), np.float32)
        g = self._warp(frame, lm68)
        if g is None:
            return frame, empty
        (x0, y0, x1, y1), m, inside, local, fw = g["box"], g["mask"], g["inside"], g["local"], g["face_w"]
        tgt = frame[y0:y1, x0:x1]
        bh, bw = tgt.shape[:2]

        def poly(idx, dil=0.0):
            p = np.zeros((bh, bw), np.uint8)
            cv2.fillPoly(p, [np.round(local[idx]).astype(np.int32)], 1)
            if dil > 0:
                k = max(3, int(dil * fw) | 1)
                p = cv2.dilate(p, np.ones((k, k), np.uint8))
            return p.astype(bool)

        upper = poly(list(range(1, 16)) + [35, 34, 33, 32, 31])
        band = poly([1] + UNDER_JAW + [15] + list(range(14, 1, -1)))
        protect = poly(list(range(60, 68)), 0.01) | poly([48, 60, 67, 66, 65, 64, 54, 55, 56, 57, 58, 59], 0.008)
        hull = np.zeros((bh, bw), np.uint8)
        hull_pts = [31, 32, 33, 34, 35, 6, 7, 8, 9, 10] + list(range(48, 60))     # nose base, chin, mouth
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(local[hull_pts]).astype(np.int32)), 1)
        kz = max(3, int(0.05 * fw) | 1)
        mzone = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kz, kz))).astype(bool) & ~protect
        region = (upper | band | mzone) & ~protect
        eyes = (poly(list(range(36, 42)), 0.05) | poly(list(range(42, 48)), 0.05)
                | poly(list(range(17, 22)), 0.04) | poly(list(range(22, 27)), 0.04))
        near = cv2.dilate(region.astype(np.uint8), np.ones((max(3, int(0.04 * fw) | 1),) * 2, np.uint8)).astype(bool)
        skin = (inside & (m > 0.5) & ~eyes & ~near).astype(np.float32)
        if region.sum() < 50 or skin.sum() < 100:
            return frame, empty

        lab = cv2.cvtColor(tgt, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[..., 0]
        mean = cv2.GaussianBlur(L, (0, 0), max(1.0, scale * fw))
        fine = L - mean

        sg = max(2.0, skin_sigma * fw)
        num = cv2.GaussianBlur(lab * skin[..., None], (0, 0), sg)
        den = cv2.GaussianBlur(skin, (0, 0), sg)[..., None]
        trust = np.clip(den / 0.15, 0, 1)
        expected = (num / np.maximum(den, 1e-4)) * trust + lab[skin > 0].mean(0) * (1 - trust)

        if rim > 0:
            kr = max(3, int(rim * fw) | 1)
            ring = cv2.dilate((upper | mzone).astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr, kr))).astype(bool)
            ring &= ~(upper | mzone) & ~protect & (np.arange(bh)[:, None] > local[33, 1])
            stubble = ring & (lab[..., 2] > 129) & (cv2.GaussianBlur(L, (0, 0), 2.0) < expected[..., 0] - 3)
            stubble = cv2.morphologyEx(stubble.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            region = region | stubble
            mzone = mzone | stubble

        fine = np.where(fine < 0, fine * (1.0 - hair), fine)
        if bright_hair > 0:
            zone = cv2.GaussianBlur(mzone.astype(np.float32), (0, 0), max(1.0, 0.015 * fw))
            fine = np.where(fine > 0, fine * (1.0 - bright_hair * np.maximum(zone, 0.6 * region)), fine)
        coarse = cv2.GaussianBlur(L, (0, 0), max(1.0, 0.06 * fw))
        all_part = cv2.GaussianBlur(region.astype(np.float32), (0, 0), max(1.0, 0.015 * fw))
        mean = mean - np.minimum(0.0, mean - coarse) * clumps * all_part     # dark beard patches
        mean = mean + np.maximum(0.0, expected[..., 0] - coarse) * lift * all_part

        new = lab.copy()
        new[..., 0] = mean + fine
        cw = color * all_part[..., None]
        new[..., 1:] = lab[..., 1:] * (1 - cw) + expected[..., 1:] * cw

        sig_soft = max(1.0, 0.025 * fw)
        kb = max(3, int(0.03 * fw) | 1)
        jaw_band = cv2.dilate((band | mzone).astype(np.uint8), np.ones((kb, kb), np.uint8)).astype(np.float32)
        # The under-jaw band and the jawline itself lie outside the pasted face: they count as face too,
        # otherwise a dark crescent of beard is left right at the jaw edge.
        on_face = np.maximum(np.clip(m * 3, 0, 1), cv2.GaussianBlur(jaw_band, (0, 0), max(1.0, 0.01 * fw)))
        soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), sig_soft) * on_face
        yy, xx = np.mgrid[0:bh, 0:bw]
        edge = np.minimum(np.minimum(yy, bh - 1 - yy), np.minimum(xx, bw - 1 - xx)).astype(np.float32)
        soft *= np.clip(edge / (2.5 * sig_soft), 0, 1)       # fade out before the box border (no straight cut)
        out_lab = lab + soft[..., None] * (new - lab)
        if edge_lines > 0:
            kw = max(5, int(0.12 * fw) | 1)
            wide = cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kw))).astype(bool)
            wide &= ~protect & ~eyes & (np.arange(bh)[:, None] > local[33, 1])
            kl = max(5, int(0.07 * fw) | 1)
            Lo = out_lab[..., 0]
            hat = cv2.morphologyEx(Lo, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kl, kl)))
            line = wide & (out_lab[..., 2] > 129) & (Lo > 40)
            gate = cv2.GaussianBlur(line.astype(np.float32), (0, 0), max(1.0, 0.01 * fw))
            gate *= np.clip(edge / (2.5 * sig_soft), 0, 1)
            lifted = edge_lines * cv2.GaussianBlur(np.clip(hat - 2.0, 0, None), (0, 0), 1.0) * gate
            out_lab[..., 0] = Lo + lifted
            soft = np.maximum(soft, np.clip(lifted / 3.0, 0, 1))
        if jaw_edge > 0:
            # The old beard's border along the jaw contour is a dark band (0.05 to 0.1 x face width) that the
            # thin-line pass above leaves: lift it with a wider black-hat, only in a band around the contour.
            contour = np.zeros((bh, bw), np.uint8)
            cv2.polylines(contour, [np.round(local[JAW]).astype(np.int32)], False, 1,
                          thickness=max(3, int(0.14 * fw)))
            contour = contour.astype(bool) & ~protect & (np.arange(bh)[:, None] > local[33, 1])
            kj = max(7, int(0.18 * fw) | 1)
            Lo = out_lab[..., 0]
            hat = cv2.morphologyEx(Lo, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kj, kj)))
            warm = (out_lab[..., 2] > 129) & (Lo > 40)
            gate = cv2.GaussianBlur((contour & warm).astype(np.float32), (0, 0), max(1.0, 0.02 * fw))
            gate *= np.clip(edge / (2.5 * sig_soft), 0, 1)
            lift_j = jaw_edge * cv2.GaussianBlur(np.clip(hat - 3.0, 0, 40), (0, 0), max(1.0, 0.01 * fw)) * gate
            out_lab[..., 0] = Lo + lift_j
            soft = np.maximum(soft, np.clip(lift_j / 3.0, 0, 1))
        out = frame.copy()
        shaved = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        out[y0:y1, x0:x1] = np.where((soft > 0.003)[..., None], shaved, tgt)   # untouched pixels stay bit-identical
        full = empty.copy()
        full[y0:y1, x0:x1] = soft
        return out, full

    @staticmethod
    def _flow_align(tgt: np.ndarray, warped: np.ndarray, core: np.ndarray, face_w: float, max_flow: float):
        """Move the warped photo so its features sit exactly on the swapped face's features.

        Dense optical flow (DIS, classical variational maths, no learned model) between the two images after
        normalising each for local brightness and contrast, so the flow follows shapes, not lighting.
        The flow is limited to max_flow x face width and faded out where there is no face.
        """
        def norm(img):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g = cv2.GaussianBlur(g, (0, 0), 1.2)
            s_ = max(2.0, 0.04 * face_w)
            mu = cv2.GaussianBlur(g, (0, 0), s_)
            sd = np.sqrt(cv2.GaussianBlur((g - mu) ** 2, (0, 0), s_)) + 4
            return np.clip(128 + 40 * (g - mu) / sd, 0, 255).astype(np.uint8)

        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = dis.calc(norm(tgt), norm(warped), None)       # tgt(x) ~ warped(x + flow(x))
        lim = max_flow * face_w
        mag = np.linalg.norm(flow, axis=2, keepdims=True)
        flow = flow * np.minimum(1.0, lim / np.maximum(mag, 1e-6))
        flow *= cv2.GaussianBlur(core, (0, 0), max(1.0, 0.03 * face_w))[..., None]
        flow = cv2.GaussianBlur(flow, (0, 0), max(1.0, 0.006 * face_w))
        h, w = core.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return cv2.remap(warped, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
