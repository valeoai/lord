"""Layouts of virtual cameras.

A camera is re-rendered as one or more *rotated virtual pinhole cameras* ("tiles") sharing a
canonical focal ``f_c`` and a fixed patch grid, so that a patch of the image backbone subtends
the same angle (``P / f_c``) whichever rig the camera came from. The number of virtual cameras,
not their size, absorbs the camera's field of view.

Everything is pure numpy: no torch, no dataset import, no I/O.

Camera frame convention: **+x right, +y down, +z forward**, intrinsics
``K = [[f,0,cx],[0,f,cy]]``.
"""

import math
from dataclasses import dataclass

import numpy as np

# Default canonical focals of ``assign_rung``.
RUNGS = (369.50, 549.40)

# Absolute angular slack on the layout criterion, in degrees. A camera exceeding the extent of
# its tiles by less than this keeps its tile count: the next row or column costs many tokens
# for a hundredth of a degree.
_LAYOUT_TOL_DEG = 0.05


def hfov_deg(f, w):
    """Full field of view (deg) of a pinhole of focal ``f`` across ``w`` pixels."""
    return 2.0 * math.degrees(math.atan(w / (2.0 * f)))



def assign_rung(f_src, rungs=RUNGS, allow_upsample=False):
    """Largest canonical focal not exceeding ``f_src``, so the re-render never upsamples.

    Raises when no rung is reachable, unless ``allow_upsample``: the lowest rung is then
    returned, and the tiles of that camera spend tokens on interpolated pixels.
    """
    reachable = [r for r in rungs if r <= f_src + 1e-9]
    if reachable:
        return max(reachable)
    if allow_upsample:
        return min(rungs)
    raise ValueError(
        f"f_src={f_src:.2f} is below every rung {tuple(rungs)}; assigning one would upsample. "
        "Pass allow_upsample=True to accept interpolated tiles."
    )

def rot_yaw(psi_rad):
    """Rotation about the camera's +y (down) axis; ``+psi`` swings the optical axis right."""
    c, s = math.cos(psi_rad), math.sin(psi_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_pitch(phi_rad):
    """Rotation about the camera's +x (right) axis; ``+phi`` swings the optical axis up."""
    c, s = math.cos(phi_rad), math.sin(phi_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


@dataclass(frozen=True)
class TileSpec:
    """One rotated virtual pinhole camera cut out of a source camera.

    ``R_tile`` maps a direction in the *tile's* frame to the *source camera's* frame, so a full
    camera-to-ego rotation composes as ``R_cam @ R_tile`` -- a camera-local rotation, right
    multiplied.
    """

    f_c: float          # canonical focal, exact -- never rounded to make pixels come out whole
    n_w: int            # tile width in patches
    n_h: int            # tile height in patches
    W_t: int            # tile width in pixels  = n_w * patch_size
    H_t: int            # tile height in pixels = n_h * patch_size
    psi_deg: float      # yaw of the tile centre off the source optical axis
    phi_deg: float      # pitch of the tile centre off the source optical axis
    col: int            # tile column, 0 .. N_h-1, left to right
    row: int            # tile row,    0 .. N_v-1, top to bottom
    f_src: float        # source focal, kept for the prefilter scale and the no-upsample assert
    # Vertical focal, when it must differ from ``f_c``. None keeps the isotropic default.
    f_c_y: float | None = None

    @property
    def fy(self):
        """Vertical focal: ``f_c_y`` when set, else isotropic ``f_c``."""
        return self.f_c if self.f_c_y is None else self.f_c_y

    @property
    def R_tile(self):
        """``R_yaw(psi) @ R_pitch(phi)``: tile frame -> source camera frame."""
        return rot_yaw(math.radians(self.psi_deg)) @ rot_pitch(math.radians(self.phi_deg))

    @property
    def K_tile(self):
        """Virtual camera intrinsics. Isotropic unless ``f_c_y`` says otherwise."""
        return np.array(
            [[self.f_c, 0.0, self.W_t / 2.0], [0.0, self.fy, self.H_t / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def t_h_deg(self):
        """Half-width of the tile in degrees."""
        return math.degrees(math.atan(self.W_t / (2.0 * self.f_c)))

    @property
    def t_v_deg(self):
        """Half-height of the tile in degrees."""
        return math.degrees(math.atan(self.H_t / (2.0 * self.fy)))

    @property
    def resample_factor(self):
        """``f_c / f_src`` at the tile centre. <= 1 when the warp downsamples."""
        return self.f_c / self.f_src

    @property
    def resample_factor_y(self):
        """Vertical counterpart of :attr:`resample_factor`; equal to it when isotropic."""
        return self.fy / self.f_src


def fixed_grid_tile_specs(
    f_src,
    W_src,
    H_src,
    n_w,
    n_h,
    f_c,
    f_c_y=None,
    patch_size=14,
    force_odd_rows=False,
    fov_deg=None,
):
    """Tiles pinned to ONE pixel grid and focal -- the same camera, repeated at angles.

    Every tile is exactly ``n_w x n_h`` patches at exactly ``f_c`` / ``f_c_y``: the extent of a
    tile is an INPUT and the tile count follows from the source's field of view. Tiles overlap
    rather than shrink, which keeps the grid fixed while still covering the source.

    Coverage is very high but not exactly total: the outermost tiles sit flush with the source
    edge, so what escapes is the frame's CORNERS, where a rectilinear tile and a curved footprint
    disagree (a fraction of a percent of the frame).

    :param f_c_y: vertical focal; ``None`` is isotropic.
    :param force_odd_rows: add a row when the row count is even, so that one row is centred
        on the optical axis.
    :param fov_deg: ``(horizontal, vertical)`` field of view to cover, for a source whose FOV is
        not its pinhole ``f_src`` / size (distorted or f-theta lenses); ``f_src`` then only sets
        the resample factor. ``vertical`` is a full angle or an ``(above, below)`` pair.
        ``None`` derives it from ``f_src``.
    """
    fy = f_c if f_c_y is None else f_c_y
    W_t, H_t = n_w * patch_size, n_h * patch_size
    # Fixed angular extent of one tile, from the grid and focal rather than from the layout.
    t_h = math.degrees(math.atan(W_t / (2.0 * f_c)))
    t_v = math.degrees(math.atan(H_t / (2.0 * fy)))

    # Vertical extent as (above, below) the optical axis. Symmetric unless fov_deg gives a pair:
    # NCore's wide f-theta cameras put the principal point at row 748 of 1080, i.e. ~45 deg
    # above the axis and ~20 deg below, and a symmetric grid would drop the top 25 deg.
    if fov_deg is None:
        fov_h, fov_v = hfov_deg(f_src, W_src), hfov_deg(f_src, H_src)
        v_up = v_down = fov_v / 2.0
    else:
        fov_h = float(fov_deg[0])
        if np.ndim(fov_deg[1]) == 0:
            v_up = v_down = float(fov_deg[1]) / 2.0
        else:
            v_up, v_down = (float(x) for x in fov_deg[1])
        fov_v = v_up + v_down
    # With the slack: a camera whose FOV equals its tile's extent to within floating point must
    # get ONE column, and a bare ceil() would round 1.0000000003 up to two.
    n_cols = max(1, math.ceil((fov_h / 2.0 - _LAYOUT_TOL_DEG) / t_h))
    n_rows = max(1, math.ceil((fov_v / 2.0 - _LAYOUT_TOL_DEG) / t_v))
    if force_odd_rows and n_rows % 2 == 0:
        n_rows += 1

    def centres(n, half_fov, t):
        """Spread ``n`` fixed-extent tiles to span the source with uniform overlap.

        The outermost tiles are packed flush with the source edge, which leaves only the
        corners of the frame outside every tile. For odd ``n`` the middle centre lands exactly
        on 0.
        """
        if n == 1:
            return [0.0]
        reach = max(0.0, half_fov - t)          # how far the outermost centres may sit off axis
        return [-reach + 2.0 * reach * i / (n - 1) for i in range(n)]

    psis = centres(n_cols, fov_h / 2.0, t_h)
    # phis are positive DOWN (phi_deg = -phis below): shift the symmetric spread onto the
    # middle of [-v_up, +v_down]. A no-op for a symmetric field.
    phis = [p + (v_down - v_up) / 2.0 for p in centres(n_rows, fov_v / 2.0, t_v)]
    return [
        TileSpec(
            f_c=float(f_c), n_w=int(n_w), n_h=int(n_h), W_t=W_t, H_t=H_t,
            psi_deg=psis[col],
            phi_deg=-phis[row],                 # row 0 is the TOP, +phi swings up
            col=col, row=row, f_src=float(f_src),
            f_c_y=None if f_c_y is None else float(f_c_y),
        )
        for row in range(n_rows)
        for col in range(n_cols)
    ]


def free_tile_spec(f_c, n_w, n_h, psi_deg, phi_deg, f_src, patch_size=14):
    """A single tile at an arbitrary pose and focal -- the pretraining sampler's constructor.

    The angular extent is *derived* from the fixed patch count and ``f_c``
    (``t = atan(n*P / 2f_c)``).
    """
    return TileSpec(
        f_c=float(f_c),
        n_w=int(n_w),
        n_h=int(n_h),
        W_t=int(n_w) * patch_size,
        H_t=int(n_h) * patch_size,
        psi_deg=float(psi_deg),
        phi_deg=float(phi_deg),
        col=0,
        row=0,
        f_src=float(f_src),
    )
