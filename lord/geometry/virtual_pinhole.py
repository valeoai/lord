"""Re-render a source frame as rotated virtual pinhole cameras.

For an ideal pinhole source the warp is exactly ``K_tile . R_tile . K_src^-1``; a distorted
or f-theta source is read through its own projection (``project``).

Minification must be prefiltered: nearly every camera is downsampled onto the canonical focal,
and an un-prefiltered gather aliases.
"""

import cv2
import numpy as np

# Sentinel written into the sampling maps for pixels the source cannot supply (behind the
# camera, or off the sensor). cv2.remap's BORDER_CONSTANT then paints them with the fill value.
_OUT_OF_FRAME = -1.0


def opencv_projector(K, dist, W, H):
    """Source projection for a pinhole camera with OpenCV radial-tangential distortion.

    ``dist`` is ``(k1, k2, p1, p2, k3)`` -- py123d's PinholeDistortion order, which is OpenCV's.
    The polynomial folds back beyond the calibrated field (nuPlan's k1 = -0.36 does well inside
    a 90 deg cone), mapping rays from outside the lens into the frame. Rays are therefore only
    projected up to the largest undistorted radius any image pixel reaches, read off the frame
    border with cv2.undistortPoints.
    """
    K = np.asarray(K, dtype=np.float64)
    k1, k2, p1, p2, k3 = (float(x) for x in dist)
    border = np.concatenate([
        np.stack([np.linspace(0, W - 1, 64), np.full(64, y)], 1) for y in (0.0, H - 1.0)
    ] + [np.stack([np.full(64, x), np.linspace(0, H - 1, 64)], 1) for x in (0.0, W - 1.0)])
    undist = cv2.undistortPointsIter(
        border[:, None].astype(np.float64), K, np.array([k1, k2, p1, p2, k3]), None, None,
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10))[:, 0]
    r_max = float(np.linalg.norm(undist, axis=1).max())

    def project(d):
        z = d[..., 2]
        in_front = z > 1e-9
        z_safe = np.where(in_front, z, 1.0)
        x, y = d[..., 0] / z_safe, d[..., 1] / z_safe
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        ok = in_front & (r2 <= (1.001 * r_max) ** 2)
        return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2], ok

    return project


def ftheta_projector(cx, cy, fw_poly, theta_max):
    """Source projection for an f-theta camera: pixel radius = fw_poly(angle off the axis).

    Same model as py123d's FThetaCameraMetadata.project_to_image. ``theta_max`` bounds the
    polynomial to the angles the image actually covers (it is not monotonic far beyond them).
    """
    fw = np.asarray(fw_poly, dtype=np.float64)

    def project(d):
        r_xy = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)
        theta = np.arctan2(r_xy, d[..., 2])
        r_px = np.polynomial.polynomial.polyval(theta, fw)
        scale = np.where(r_xy > 1e-12, r_px / np.maximum(r_xy, 1e-12), 0.0)
        return cx + scale * d[..., 0], cy + scale * d[..., 1], theta <= theta_max

    return project


def pinhole_lens(K, dist, W, H):
    """``(project, fov_deg)`` of a pinhole camera with OpenCV radial-tangential distortion
    ``dist`` (k1, k2, p1, p2, k3), for rendering tiles through the real lens; ``(None, None)``
    when there is no distortion (the ideal pinhole ``K``).

    ``fov_deg`` is ``(horizontal, (above, below))``: horizontally the symmetric extent around the
    principal point (the smaller side), vertically both sides -- the field the lens really covers
    (nuPlan, k1 = -0.36: 72 deg horizontally, not the 63.7 its pinhole ``fx`` implies), which is
    what tile poses must be sampled inside. Shared by the datasets and the driving planner, so
    pretraining, finetuning and planning cut the same tiles out of one frame.
    """
    dist = None if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
    if dist is None or dist.size == 0 or not np.any(np.abs(dist) > 0):
        return None, None
    K = np.asarray(K, dtype=np.float64)
    cx, cy = K[0, 2], K[1, 2]
    pts = np.array([[0.0, cy], [W - 1.0, cy], [cx, 0.0], [cx, H - 1.0]])
    n = cv2.undistortPointsIter(pts[:, None], K, dist, None, None,
                                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10))[:, 0]
    fov = (2.0 * np.degrees(np.arctan(min(abs(n[0, 0]), abs(n[1, 0])))),
           (np.degrees(np.arctan(abs(n[2, 1]))), np.degrees(np.arctan(abs(n[3, 1])))))
    return opencv_projector(K, dist, W, H), fov


def tile_grid(spec, K_src, W_src, H_src, project=None):
    """Sampling maps into the source frame for one tile.

    :param project: optional ``d_src (..., 3) -> (x, y, ok)`` for a source that is not an ideal
        pinhole (:func:`opencv_projector`, :func:`ftheta_projector`); ``K_src`` is then unused
        here. ``None`` is the ideal pinhole ``K_src``.
    :returns: ``(map_x, map_y, valid)`` -- float32 ``(H_t, W_t)`` absolute source-pixel maps for
        ``cv2.remap``, and a bool mask of the output pixels the source can actually supply.
    """
    K_src = np.asarray(K_src, dtype=np.float64)
    fx, fy, cx, cy = K_src[0, 0], K_src[1, 1], K_src[0, 2], K_src[1, 2]

    # Ray through each output pixel CENTRE, in the tile's own frame. The two axes use their own
    # focal (a tile may be anisotropic).
    u = (np.arange(spec.W_t, dtype=np.float64) + 0.5 - spec.W_t / 2.0) / spec.f_c
    v = (np.arange(spec.H_t, dtype=np.float64) + 0.5 - spec.H_t / 2.0) / spec.fy
    uu, vv = np.meshgrid(u, v)
    d_local = np.stack([uu, vv, np.ones_like(uu)], axis=-1)

    # Tile frame -> source camera frame, then project. Normalizing d is unnecessary here: the
    # projection divides by z, which is scale-invariant.
    d_src = d_local @ spec.R_tile.T

    if project is None:
        z = d_src[..., 2]
        in_front = z > 1e-9
        z_safe = np.where(in_front, z, 1.0)
        map_x = fx * (d_src[..., 0] / z_safe) + cx
        map_y = fy * (d_src[..., 1] / z_safe) + cy
    else:
        map_x, map_y, in_front = project(d_src)

    valid = (
        in_front
        & (map_x >= 0.0)
        & (map_x <= W_src - 1.0)
        & (map_y >= 0.0)
        & (map_y <= H_src - 1.0)
    )
    map_x = np.where(valid, map_x, _OUT_OF_FRAME)
    map_y = np.where(valid, map_y, _OUT_OF_FRAME)
    return map_x.astype(np.float32), map_y.astype(np.float32), valid


def prefilter_sigma(spec, prefilter_k=0.5):
    """Gaussian sigma, in SOURCE pixels, for the minification ``s = f_c / f_src``:
    ``sigma = k / s``."""
    return prefilter_k / spec.resample_factor


def prefilter(im, sigma):
    """Separable Gaussian on the source frame. A no-op below the point where it moves a pixel."""
    if sigma <= 0.5:
        return im
    # Kernel wide enough not to truncate the tail; cv2 derives it from sigma when ksize=(0,0).
    return cv2.GaussianBlur(im, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REPLICATE)


def render_tiles(im_src, K_src, specs, prefilter_k=0.5, fill=None, interpolation=cv2.INTER_CUBIC,
                 allow_upsample=False, project=None):
    """Render every tile of one camera. Blurs the source once, then gathers per tile.

    All tiles of a camera share ``f_c`` and therefore share the prefilter.

    :param fill: per-channel value for pixels the source cannot supply; defaults to the frame's
        own per-channel mean, which keeps the invalid regions off the ViT's contrast statistics.
    :param allow_upsample: permit ``f_c > f_src``. Off by default: a tile that upsamples spends
        tokens on interpolated pixels. Needed to pin every camera of a heterogeneous rig to ONE
        canonical focal.
    :param project: forwarded to :func:`tile_grid`, for a source that is not an ideal pinhole.
    :returns: ``[(tile_uint8, valid_mask), ...]``, aligned with ``specs``.
    """
    H_src, W_src = im_src.shape[:2]
    assert specs, "no tiles requested"
    assert allow_upsample or all(
        max(s.resample_factor, s.resample_factor_y) <= 1.0 + 1e-9 for s in specs
    ), "a tile would upsample (pass allow_upsample=True if that is meant)"

    if fill is None:
        # cv2.mean, not ndarray.mean: same value, much faster on a full frame.
        channels = im_src.shape[2] if im_src.ndim == 3 else 1
        fill = (cv2.mean(im_src)[:channels] if channels <= 4
                else im_src.reshape(-1, channels).mean(axis=0))
    fill = tuple(float(x) for x in np.atleast_1d(fill))

    blurred = prefilter(im_src, prefilter_sigma(specs[0], prefilter_k))

    out = []
    for spec in specs:
        map_x, map_y, valid = tile_grid(spec, K_src, W_src, H_src, project=project)
        tile = cv2.remap(
            blurred, map_x, map_y,
            interpolation=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=fill,
        )
        out.append((tile, valid))
    return out


def render_tile(im_src, K_src, spec, prefilter_k=0.5, fill=None, interpolation=cv2.INTER_CUBIC,
                allow_upsample=False):
    """Single-tile wrapper over :func:`render_tiles` (the pretraining sampler's path)."""
    return render_tiles(im_src, K_src, [spec], prefilter_k, fill, interpolation,
                        allow_upsample=allow_upsample)[0]
