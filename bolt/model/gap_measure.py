"""Fix 1: the corrected gap measurement (the narrowest passage between two walls ahead, in the perception the model
reads). Fixes three measurement bugs of feas.gap_from_points: pixel holes read as gaps, solid far walls read as
gaps, and door frames / leaves at slightly different depths. Used by the bolt arm (BOLT_GAP_FIX=1).

Details:
gap measurement v0.5. Same definition (narrowest passage between two tall walls),
three measurement bugs fixed:
  F1 pixel holes : a hole narrower than the depth sampling at that range is not a gap (close runs over 2.5 pixel pitches)
  F2 see-through : a gap must be SEEN THROUGH (points beyond it along the same bearing); a solid far wall has none
  F3 depth window: both sides may be at slightly different depths (door frame / leaf / cabinet): blocking cells are unioned
                   over WIN m along the travel direction (the robot's own body length) instead of one 0.1 m slice
"""

import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)
import numpy as np, feas as FE

PITCH = 2 * np.tan(np.radians(41.1)) / 128


def gap_from_points(
    P, x_rng=(0.2, 5.0), h_low=(0.15, 0.5), h_wall=0.8, y_wall=1.2, y_ctr=0.5, slab=0.1, min_pts=3, WIN=0.3, F=(1, 1, 1)
):
    if P is None or len(P) == 0:
        return 9.9, float("nan")
    m = (
        (P[:, 0] >= x_rng[0])
        & (P[:, 0] <= x_rng[1])
        & (np.abs(P[:, 1]) < y_wall)
        & (P[:, 2] >= h_low[0])
        & (P[:, 2] <= 2.0)
    )
    Q = P[m]
    best, xb = 9.9, float("nan")
    if len(Q) == 0:
        return best, xb
    edges = np.arange(-y_wall, y_wall + 1e-9, 0.02)
    nb = len(edges) - 1
    B = P[(P[:, 2] < 2.0) & (P[:, 0] > 0.2)]
    bear = B[:, 1] / B[:, 0]
    xsl = np.arange(x_rng[0], x_rng[1], slab)
    BL, TL, N = [], [], []
    for x0 in xsl:
        S = Q[(Q[:, 0] >= x0) & (Q[:, 0] < x0 + slab)]
        N.append(len(S))
        BL.append(np.histogram(S[S[:, 2] <= h_low[1], 1], edges)[0] >= 2)
        TL.append(np.histogram(S[S[:, 2] >= h_wall, 1], edges)[0] >= 1)
    k = max(1, int(round(WIN / slab))) if F[2] else 1
    for i, x0 in enumerate(xsl):
        j = slice(i, min(len(xsl), i + k))
        if sum(N[j]) < min_pts:
            continue
        blk = np.any(BL[j], 0)
        tall = np.any(TL[j], 0)
        if blk.sum() < 2:
            continue
        idx = np.flatnonzero(blk)
        xc = x0 + 0.5 * slab * (k if F[2] else 1)
        hole = (2.5 * PITCH * xc) if F[0] else 0.0
        runs = []
        a = idx[0]
        p = idx[0]
        for q in idx[1:]:
            if (q - p - 1) * 0.02 > max(hole, 1e-6):
                runs.append((a, p))
                a = q
            p = q
        runs.append((a, p))
        runs = [(r0, r1, bool(tall[max(0, r0 - 1) : r1 + 2].any())) for r0, r1 in runs]
        wb_ = None
        for (a0, a1, wa), (b0, b1, wb) in zip(runs[:-1], runs[1:]):
            lo, hi = edges[a1 + 1], edges[b0]
            if not (wa and wb) or hi - lo < 0.04 or not (hi > -y_ctr and lo < y_ctr):
                continue
            if F[1]:
                e = np.linspace(lo, hi, 5) / xc
                far = B[:, 0] > x0 + (WIN if F[2] else slab) + 0.15
                if (np.histogram(bear[far], e)[0] >= 2).sum() < 3:
                    continue
            wb_ = max(wb_ or 0.0, float(hi - lo))
        if wb_ is not None and wb_ < best:
            best, xb = wb_, float(xc if not F[2] else x0 + slab / 2)
    return best, xb
