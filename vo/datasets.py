"""Sequence loaders. A sequence exposes:
    K (3x3), timestamps (N,), gt (N,4,4 camera-to-world, or None), len(seq), seq.image(i) -> uint8 gray.
"""
import glob
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


class KittiSequence:
    """Expects  <root>/sequences/<seq>/{image_0/*.png, calib.txt, times.txt}  and
    <root>/poses/<seq>.txt  (poses come in a separate small KITTI zip)."""

    def __init__(self, root, seq):
        root = Path(root).resolve()
        candidates = (
            root / "sequences" / str(seq),
            root / "dataset" / "sequences" / str(seq),
        )
        d = next((path for path in candidates if path.is_dir()), candidates[0])
        self.files = sorted(glob.glob(str(d / "image_0" / "*.png")))
        if not self.files:
            raise FileNotFoundError(f"no images in {d}/image_0")
        calibration_candidates = [d / "calib.txt"]
        calibration_candidates.extend(
            parent / "data_odometry_calib" / "sequences" / str(seq) / "calib.txt"
            for parent in (root, *root.parents)
        )
        calibration_file = next(
            (path for path in calibration_candidates if path.is_file()),
            calibration_candidates[0],
        )
        with calibration_file.open() as f:
            P = None
            for line in f:
                if line.startswith("P0:"):
                    P = np.array(line.split()[1:], dtype=float).reshape(3, 4)
                    break
        if P is None:
            raise ValueError(f"no P0 projection matrix in {calibration_file}")
        self.K = P[:3, :3].copy()
        self.timestamps = np.atleast_1d(np.loadtxt(d / "times.txt"))
        if len(self.timestamps) != len(self.files):
            raise ValueError(
                f"timestamp/image count mismatch in {d}: "
                f"{len(self.timestamps)} timestamps, {len(self.files)} images"
            )
        pose_candidates = [
            root / "poses" / f"{seq}.txt",
            root / "dataset" / "poses" / f"{seq}.txt",
        ]
        pose_candidates.extend(
            parent / "data_odometry_poses" / "poses" / f"{seq}.txt"
            for parent in (root, *root.parents)
        )
        pf = next((path for path in pose_candidates if path.is_file()), None)
        self.gt = None
        if pf is not None:
            raw = np.loadtxt(pf).reshape(-1, 3, 4)
            if len(raw) != len(self.files):
                raise ValueError(
                    f"pose/image count mismatch for sequence {seq}: "
                    f"{len(raw)} poses, {len(self.files)} images ({pf})"
                )
            if not np.isfinite(raw).all():
                raise ValueError(f"non-finite pose value in {pf}")
            self.gt = np.tile(np.eye(4), (len(raw), 1, 1))
            self.gt[:, :3, :] = raw

    def __len__(self):
        return len(self.files)

    def image(self, i):
        return cv2.imread(self.files[i], cv2.IMREAD_GRAYSCALE)


class FourSeasonsSequence:
    """Undistorted cam0 images with timestamp-matched, globally optimized poses.

    GNSSPoses.txt contains camera-to-world poses at keyframe timestamps, not every
    image. Poses are converted to the local GPS/ENU frame using the documented
    inverse(transform_w_gpsw) @ transform_S_AS chain; per-pose GNSS scale is
    applied to translation. Only exact image/pose timestamp matches are retained.
    """

    def __init__(self, root):
        root = Path(root).resolve()
        if (root / "undistorted_images" / "cam0").is_dir():
            sequence_dir = root
        elif (root / "4Seasons-Winter" / "undistorted_images" / "cam0").is_dir():
            sequence_dir = root / "4Seasons-Winter"
        else:
            raise FileNotFoundError(
                f"could not find undistorted_images/cam0 under {root} or {root / '4Seasons-Winter'}"
            )

        reference_candidates = (
            root / "4Seasons-Winter-ReferencePoints",
            sequence_dir.parent / "4Seasons-Winter-ReferencePoints",
            root,
        )
        reference_dir = next(
            (path for path in reference_candidates if (path / "GNSSPoses.txt").is_file()),
            None,
        )
        if reference_dir is None:
            raise FileNotFoundError(f"could not find GNSSPoses.txt near {sequence_dir}")

        calibration_candidates = (
            root / "calibration",
            sequence_dir.parent / "calibration",
            reference_dir.parent / "calibration",
            root,
        )
        calibration_file = next(
            (path / "undistorted_calib_0.txt" for path in calibration_candidates
             if (path / "undistorted_calib_0.txt").is_file()),
            None,
        )
        if calibration_file is None:
            raise FileNotFoundError(f"could not find undistorted_calib_0.txt near {sequence_dir}")

        calib_lines = calibration_file.read_text().splitlines()
        calibration = calib_lines[0].split()
        if len(calibration) < 5 or calibration[0] != "Pinhole":
            raise ValueError(f"unsupported cam0 calibration in {calibration_file}")
        fx, fy, cx, cy = map(float, calibration[1:5])
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

        image_by_timestamp = {
            int(path.stem): str(path)
            for path in (sequence_dir / "undistorted_images" / "cam0").glob("*.png")
        }
        if not image_by_timestamp:
            raise FileNotFoundError(f"no cam0 PNG images in {sequence_dir / 'undistorted_images' / 'cam0'}")

        timestamps_by_ns = {}
        times_file = sequence_dir / "times.txt"
        for line_number, line in enumerate(times_file.read_text().splitlines(), start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 2:
                raise ValueError(f"invalid timestamp row {line_number} in {times_file}")
            timestamps_by_ns[int(fields[0])] = float(fields[1])

        transform_s_as, transform_w_gpsw = self._read_world_transforms(
            reference_dir / "Transformations.txt"
        )
        transform_to_enu = np.linalg.inv(transform_w_gpsw) @ transform_s_as
        world_rotation = transform_to_enu[:3, :3]

        self.files = []
        self.timestamps = []
        gt_poses = []
        pose_file = reference_dir / "GNSSPoses.txt"
        for line_number, line in enumerate(pose_file.read_text().splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split(",")
            if len(fields) < 9:
                raise ValueError(f"invalid pose row {line_number} in {pose_file}")
            timestamp_ns = int(fields[0])
            if timestamp_ns not in image_by_timestamp:
                raise ValueError(f"GNSS pose timestamp {timestamp_ns} has no matching cam0 image")
            if timestamp_ns not in timestamps_by_ns:
                raise ValueError(f"GNSS pose timestamp {timestamp_ns} has no matching times.txt row")

            translation = np.asarray(fields[1:4], dtype=float)
            quaternion_xyzw = np.asarray(fields[4:8], dtype=float)
            scale = float(fields[8])
            if not np.isfinite(translation).all() or not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"invalid pose values at row {line_number} in {pose_file}")

            pose = np.eye(4)
            pose[:3, :3] = world_rotation @ Rotation.from_quat(quaternion_xyzw).as_matrix()
            pose[:3, 3] = world_rotation @ (scale * translation) + transform_to_enu[:3, 3]
            self.files.append(image_by_timestamp[timestamp_ns])
            self.timestamps.append(timestamps_by_ns[timestamp_ns])
            gt_poses.append(pose)

        if not gt_poses:
            raise ValueError(f"no timestamp-matched GNSS poses in {pose_file}")
        self.timestamps = np.asarray(self.timestamps, dtype=float)
        self.gt = np.asarray(gt_poses)

    @staticmethod
    def _read_world_transforms(path):
        wanted = {"transform_S_AS", "transform_w_gpsw"}
        transforms = {}
        lines = path.read_text().splitlines()
        for index, line in enumerate(lines):
            line = line.strip()
            if not line.startswith("#"):
                continue
            name = line[1:].split(":", 1)[0].strip()
            if name not in wanted:
                continue
            values_line = next(
                (candidate.strip() for candidate in lines[index + 1:]
                 if candidate.strip() and not candidate.strip().startswith("#")),
                None,
            )
            if values_line is None:
                raise ValueError(f"missing values for {name} in {path}")
            values = np.asarray(values_line.split(","), dtype=float)
            if values.shape != (7,):
                raise ValueError(f"expected 7 values for {name} in {path}")
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(values[3:7]).as_matrix()
            matrix[:3, 3] = values[:3]
            transforms[name] = matrix
        missing = wanted.difference(transforms)
        if missing:
            raise ValueError(f"missing {', '.join(sorted(missing))} in {path}")
        return transforms["transform_S_AS"], transforms["transform_w_gpsw"]

    def __len__(self):
        return len(self.files)

    def image(self, i):
        image = cv2.imread(self.files[i], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"could not read image {self.files[i]}")
        return image


def load_sequence(dataset, root, seq=None):
    if dataset == "kitti":
        return KittiSequence(root, seq)
    if dataset == "4seasons":
        return FourSeasonsSequence(root)
    raise ValueError(dataset)
