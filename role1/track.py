"""
track.py - the fixed closed-loop race track used in the common task.

The track is an oval with a small wobble. It is stored as:
  * a centerline (N points, counter-clockwise),
  * an inner and an outer wall (closed polylines offset from the centerline),
  * pre-computed arrays so that the hot functions (locate, cast_rays) are fast.

Coordinates are in "world units" (think metres), x to the right and y up.
"""
import numpy as np


def _area(poly):
    """Absolute polygon area (shoelace formula). Used to tell inner from outer wall."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class Track:
    def __init__(self, n_points=300, a=50.0, b=32.0, wobble=0.25, twist=0.07, half_width=3.5):
        self.n = int(n_points)
        self.half_width = float(half_width)

        # ---- centerline: an ellipse with a gentle 3-lobe wobble -------------
        theta = np.linspace(0.0, 2.0 * np.pi, self.n, endpoint=False)
        shape = 1.0 + wobble * np.sin(3.0 * theta)
        self.center = np.stack(
            [a * np.cos(theta) * shape, b * np.sin(theta) * shape], axis=1
        )

        # ---- segment data (segment i goes from point i to point i+1) --------
        nxt = np.roll(self.center, -1, axis=0)
        prv = np.roll(self.center, 1, axis=0)
        self.seg = nxt - self.center
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        self.seg_len2 = self.seg_len ** 2
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])  # arc length at each point
        self.length = float(self.seg_len.sum())                            # total lap length

        # ---- tangent / normal at each centerline point ----------------------
        tangent = nxt - prv
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tangent_angle = np.arctan2(tangent[:, 1], tangent[:, 0])
        self.normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)  # points to the left

        # ---- walls ----------------------------------------------------------
        left = self.center + self.normal * self.half_width
        right = self.center - self.normal * self.half_width
        if _area(left) > _area(right):
            self.outer_wall, self.inner_wall = left, right
        else:
            self.outer_wall, self.inner_wall = right, left

        # Wall segments for ray casting: start points P and vectors R (end - start)
        walls = [left, right]
        self.wall_p = np.concatenate(walls)
        self.wall_r = np.concatenate([np.roll(w, -1, axis=0) - w for w in walls])

    # ------------------------------------------------------------------ helpers
    def bounds(self):
        """(xmin, xmax, ymin, ymax) of the outer wall - used by the renderer."""
        o = self.outer_wall
        return o[:, 0].min(), o[:, 0].max(), o[:, 1].min(), o[:, 1].max()

    def locate(self, pos, hint=None, window=10):
        """
        Find where `pos` is relative to the centerline.

        Returns (index, s, dist):
          index - index of the centerline segment the car is on
          s     - continuous arc-length position along the track (0 .. length)
          dist  - distance from the centerline

        If `hint` (the previous index) is given, only a small window around it is
        searched, which is much faster than searching all points.
        """
        pos = np.asarray(pos, dtype=np.float64)
        if hint is None:
            cand = np.arange(self.n)
        else:
            cand = (hint + np.arange(-window, window + 1)) % self.n
        d2 = np.sum((self.center[cand] - pos) ** 2, axis=1)
        j = int(cand[np.argmin(d2)])

        best = None
        for i in ((j - 1) % self.n, j):        # the two segments touching point j
            a = self.center[i]
            t = np.clip(np.dot(pos - a, self.seg[i]) / self.seg_len2[i], 0.0, 1.0)
            dist = float(np.linalg.norm(pos - (a + t * self.seg[i])))
            if best is None or dist < best[0]:
                best = (dist, i, t)
        dist, i, t = best
        s = float(self.cum[i] + t * self.seg_len[i])
        return i, s, dist

    def cast_rays(self, origin, angles, max_range):
        """
        Vectorised ray / wall-segment intersection.

        origin    : (2,) ray start
        angles    : (R,) absolute ray angles in radians
        max_range : rays never report more than this

        Returns (R,) distances to the nearest wall (or max_range if nothing is hit).

        Maths: solve  origin + t*d = p + u*r  for t (distance along the ray) and
        u (position along the wall segment, must be in [0, 1]).
        """
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)       # (R, 2) ray directions
        w = self.wall_p - np.asarray(origin)                           # (M, 2)
        r = self.wall_r                                                # (M, 2)

        denom = d[:, 0, None] * r[None, :, 1] - d[:, 1, None] * r[None, :, 0]   # cross(d, r)
        t_num = w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]                           # cross(w, r)
        u_num = w[None, :, 0] * d[:, 1, None] - w[None, :, 1] * d[:, 0, None]   # cross(w, d)

        with np.errstate(divide="ignore", invalid="ignore"):
            t = t_num[None, :] / denom
            u = u_num / denom
        valid = (np.abs(denom) > 1e-9) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        t = np.where(valid, t, max_range)
        return np.minimum(t.min(axis=1), max_range)