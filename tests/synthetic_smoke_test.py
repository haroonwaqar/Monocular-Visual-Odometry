"""End-to-end check with NO dataset: renders a synthetic 3D scene with known camera motion,
runs the classical front ends and prints ATE. Run:  python tests/synthetic_smoke_test.py"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vo.evaluate import evaluate
from vo.frontends import make_frontend
from vo.pipeline import run_vo


class SyntheticSequence:
    def __init__(self, n=60, seed=1):
        rng = np.random.default_rng(seed)
        self.W, self.H, f = 640, 480, 500.0
        self.K = np.array([[f, 0, 320.0], [0, f, 240.0], [0, 0, 1]])
        self.pts = np.c_[rng.uniform(-25, 25, 30000), rng.uniform(-6, 6, 30000), rng.uniform(3, 130, 30000)]
        self.gray = rng.uniform(80, 255, 30000)
        self.timestamps = np.arange(n) * 0.1
        gt = []
        for i in range(n):
            yaw = 0.25 * np.sin(i / 12.0)
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(np.array([0, yaw, 0.0]))[0]
            T[:3, 3] = [2.0 * np.sin(i / 20.0), 0, 0.8 * i]
            gt.append(T)
        self.gt = np.array(gt)

    def __len__(self):
        return len(self.gt)

    def image(self, i):
        T = np.linalg.inv(self.gt[i])
        P = self.pts @ T[:3, :3].T + T[:3, 3]
        m = P[:, 2] > 1.0
        P, g = P[m], self.gray[m]
        uv = (self.K @ P.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        img = np.zeros((self.H, self.W), np.float32)
        for (u, v), z, c in zip(uv, P[:, 2], g):
            if 0 <= u < self.W and 0 <= v < self.H:
                cv2.circle(img, (int(u), int(v)), max(1, int(18 / z)), float(c), -1)
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    seq = SyntheticSequence()
    for name in ("orb", "sift", "akaze"):
        res = run_vo(seq, make_frontend(name), scale_mode="gt")
        with tempfile.TemporaryDirectory() as d:
            m = evaluate(res["poses"], seq.gt[res["idxs"]], seq.timestamps[res["idxs"]], d)
        print(f"{name:6s} ATE={m['ate_rmse_m']:.3f} m  align_scale={m['align_scale']:.3f}  "
              f"failed={sum(r['failed'] for r in res['rows'])}  "
              f"inliers={np.mean([r['n_pose_inliers'] for r in res['rows']]):.0f}")
