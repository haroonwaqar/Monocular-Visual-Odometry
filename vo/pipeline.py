"""Frame-to-frame monocular VO. Only the front end changes between experiments."""
import time

import numpy as np

from .degrade import degrade
from .geometry import estimate_relative_pose, motion_matrix


def run_vo(seq, frontend, stride=1, max_frames=None, scale_mode="gt",
           degrade_kind="none", degrade_level=0.0, min_inliers=15, lost_after=5, seed=0):
    """scale_mode 'gt': each step's length is taken from ground truth (isolates rotation/direction
    errors; a stated limitation). 'unit': every step has length 1 (shape is then unreliable)."""
    idxs = list(range(0, len(seq), stride))
    if max_frames:
        idxs = idxs[:max_frames]
    if scale_mode == "gt" and seq.gt is None:
        raise ValueError("scale_mode='gt' needs ground-truth poses")

    poses, rows = [np.eye(4)], []
    M_last = np.eye(4)
    M_last[2, 3] = 1.0              # until a motion is estimated, assume straight ahead (vehicle)
    fails, first_lost = 0, None
    img = degrade(seq.image(idxs[0]), degrade_kind, degrade_level, seed + idxs[0])
    t0 = time.perf_counter()
    f_prev = frontend.extract(img)
    t_first = time.perf_counter() - t0

    for k in range(1, len(idxs)):
        i0, i1 = idxs[k - 1], idxs[k]
        step = float(np.linalg.norm(seq.gt[i1][:3, 3] - seq.gt[i0][:3, 3])) if scale_mode == "gt" else 1.0
        img = degrade(seq.image(i1), degrade_kind, degrade_level, seed + i1)

        ta = time.perf_counter()
        f_cur = frontend.extract(img)
        tb = time.perf_counter()
        p0, p1 = frontend.match(f_prev, f_cur)
        tc = time.perf_counter()
        res = estimate_relative_pose(p0, p1, seq.K)

        n_pose = n_ransac = 0
        failed = True
        if res is not None:
            R, t, n_pose, n_ransac = res
            if n_pose >= min_inliers:
                M_last, failed = motion_matrix(R, t, step), False
        if failed:                      # constant-velocity fallback, direction kept, length from step
            d = M_last[:3, 3]
            M_last = M_last.copy()
            M_last[:3, 3] = d / (np.linalg.norm(d) + 1e-12) * step
        fails = fails + 1 if failed else 0
        if fails >= lost_after and first_lost is None:
            first_lost = k

        poses.append(poses[-1] @ M_last)
        rows.append(dict(frame=i1, n_matches=len(p0), n_ransac_inliers=n_ransac,
                         n_pose_inliers=n_pose, failed=int(failed),
                         t_extract=tb - ta, t_match=tc - tb, t_total=tc - ta))
        f_prev = f_cur

    return dict(poses=np.array(poses), idxs=idxs, rows=rows, first_lost=first_lost, t_first=t_first)
