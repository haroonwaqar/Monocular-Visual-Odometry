"""Feature front ends. All share one interface so only the features change.

    feats = fe.extract(gray_uint8)          # per frame (cached by the pipeline)
    pts0, pts1 = fe.match(feats0, feats1)   # matched pixel coordinates, Nx2 float32

Fairness: every front end uses the same keypoint budget (n_features).
"""
import cv2
import numpy as np

CLASSICAL = ("orb", "sift", "akaze")
LEARNED = ("superpoint_lightglue", "sift_lightglue")
ALL_FRONTENDS = CLASSICAL + LEARNED

_EMPTY = (np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32))


def _make_akaze():
    """OpenCV 4.x has cv2.AKAZE_create; OpenCV 5.x moved AKAZE to contrib. Pin opencv-python<5."""
    for getter in (lambda: cv2.AKAZE_create, lambda: cv2.xfeatures2d.AKAZE_create,
                   lambda: cv2.xfeatures2d_AKAZE.create):
        try:
            return getter()()
        except AttributeError:
            continue
    raise RuntimeError("AKAZE not found in this OpenCV build. Run: pip install 'opencv-python<5'")


class ClassicalFrontend:
    def __init__(self, name, n_features=3000, ratio=0.75):
        self.name, self.n, self.ratio = name, n_features, ratio
        if name == "orb":
            self.det, norm = cv2.ORB_create(nfeatures=n_features), cv2.NORM_HAMMING
        elif name == "sift":
            self.det, norm = cv2.SIFT_create(nfeatures=n_features), cv2.NORM_L2
        elif name == "akaze":
            self.det, norm = _make_akaze(), cv2.NORM_HAMMING
        else:
            raise ValueError(name)
        self.bf = cv2.BFMatcher(norm)

    def extract(self, img):
        kps = self.det.detect(img, None)
        kps = sorted(kps, key=lambda k: -k.response)[: self.n]   # same budget for all
        kps, des = self.det.compute(img, kps)
        if des is None or len(kps) == 0:
            return np.zeros((0, 2), np.float32), None
        return np.float32([k.pt for k in kps]), des

    def match(self, f0, f1):
        (p0, d0), (p1, d1) = f0, f1
        if d0 is None or d1 is None or len(p0) < 8 or len(p1) < 8:
            return _EMPTY
        good = []
        for pair in self.bf.knnMatch(d0, d1, k=2):
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                good.append(pair[0])
        if not good:
            return _EMPTY
        a = np.float32([p0[m.queryIdx] for m in good])
        b = np.float32([p1[m.trainIdx] for m in good])
        return a, b


class LightGlueFrontend:
    """SuperPoint+LightGlue or SIFT+LightGlue (pip install git+https://github.com/cvg/LightGlue.git)."""

    def __init__(self, features, n_features=3000, device="cpu"):
        import torch
        from lightglue import LightGlue, SIFT, SuperPoint
        from lightglue.utils import rbd

        self.torch, self.rbd = torch, rbd
        self.dev = torch.device(device)
        self.name = f"{features}_lightglue"
        if features == "superpoint":
            self.ext = SuperPoint(max_num_keypoints=n_features)
        elif features == "sift":
            self.ext = SIFT(max_num_keypoints=n_features, backend="opencv")
        else:
            raise ValueError(features)
        self.ext = self.ext.eval().to(self.dev)
        self.matcher = LightGlue(features=features).eval().to(self.dev)

    def _tensor(self, img):
        t = self.torch.from_numpy(img).float() / 255.0
        return t[None].repeat(3, 1, 1).to(self.dev)          # 3xHxW in [0,1]

    def extract(self, img):
        with self.torch.no_grad():
            return self.ext.extract(self._tensor(img))

    def match(self, f0, f1):
        with self.torch.no_grad():
            out = self.matcher({"image0": f0, "image1": f1})
            f0, f1, out = [self.rbd(x) for x in (f0, f1, out)]
            m = out["matches"]
            if m.shape[0] == 0:
                return _EMPTY
            a = f0["keypoints"][m[:, 0]].cpu().numpy().astype(np.float32)
            b = f1["keypoints"][m[:, 1]].cpu().numpy().astype(np.float32)
        return a, b


def make_frontend(name, n_features=3000, device="cpu"):
    if name in CLASSICAL:
        return ClassicalFrontend(name, n_features)
    if name == "superpoint_lightglue":
        return LightGlueFrontend("superpoint", n_features, device)
    if name == "sift_lightglue":
        return LightGlueFrontend("sift", n_features, device)
    raise ValueError(f"unknown front end {name}; choose from {ALL_FRONTENDS}")
