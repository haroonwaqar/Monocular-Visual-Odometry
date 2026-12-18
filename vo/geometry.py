"""Two-view geometry: essential matrix + RANSAC + pose recovery (no BA, no loop closure)."""
import cv2
import numpy as np


def estimate_relative_pose(pts0, pts1, K, thresh=1.0, prob=0.999):
    """Return (R, t_unit, n_pose_inliers, n_ransac_inliers) or None.

    Convention (OpenCV): x_cur = R @ x_prev + t, with |t| = 1.
    """
    if len(pts0) < 8:
        return None
    p0 = np.ascontiguousarray(pts0, dtype=np.float64)
    p1 = np.ascontiguousarray(pts1, dtype=np.float64)
    E, mask = cv2.findEssentialMat(p0, p1, K, method=cv2.RANSAC, prob=prob, threshold=thresh)
    if E is None or mask is None:
        return None
    E = E[:3]                                   # OpenCV may stack several solutions
    n_pose, R, t, _ = cv2.recoverPose(E, p0, p1, K, mask=mask.copy())
    return R, t.ravel(), int(n_pose), int(mask.sum())


def motion_matrix(R, t, scale):
    """Camera motion T_prev_cur (pose of the current camera in the previous camera frame)."""
    T_cur_prev = np.eye(4)
    T_cur_prev[:3, :3], T_cur_prev[:3, 3] = R, t * scale
    return np.linalg.inv(T_cur_prev)
