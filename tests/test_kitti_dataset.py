import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vo.datasets import KittiSequence


class KittiSequenceTest(unittest.TestCase):
    def test_discovers_sibling_poses_and_calibration(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_sequence = root / "kitti_odometry_gray" / "dataset" / "sequences" / "00"
            (image_sequence / "image_0").mkdir(parents=True)
            (image_sequence / "image_0" / "000000.png").write_bytes(
                cv2.imencode(".png", np.zeros((2, 3), dtype=np.uint8))[1].tobytes()
            )
            (image_sequence / "times.txt").write_text("0.0\n")

            calibration = root / "data_odometry_calib" / "sequences" / "00"
            calibration.mkdir(parents=True)
            (calibration / "calib.txt").write_text(
                "P0: 10 0 1 0 0 11 2 0 0 0 1 0\n"
            )

            poses = root / "data_odometry_poses" / "poses"
            poses.mkdir(parents=True)
            (poses / "00.txt").write_text(
                "1 0 0 4 0 1 0 5 0 0 1 6\n"
            )

            sequence = KittiSequence(root / "kitti_odometry_gray", "00")

            np.testing.assert_array_equal(
                sequence.K,
                np.array([[10, 0, 1], [0, 11, 2], [0, 0, 1]], dtype=float),
            )
            self.assertEqual(len(sequence), 1)
            np.testing.assert_array_equal(sequence.gt[0, :3, 3], [4, 5, 6])

    def test_rejects_pose_image_count_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            sequence_dir = root / "sequences" / "00"
            (sequence_dir / "image_0").mkdir(parents=True)
            cv2.imwrite(str(sequence_dir / "image_0" / "000000.png"), np.zeros((2, 3), dtype=np.uint8))
            (sequence_dir / "times.txt").write_text("0.0\n")
            (sequence_dir / "calib.txt").write_text(
                "P0: 10 0 1 0 0 10 1 0 0 0 1 0\n"
            )
            (root / "poses").mkdir()
            (root / "poses" / "00.txt").write_text(
                "1 0 0 0 0 1 0 0 0 0 1 0\n"
                "1 0 0 1 0 1 0 0 0 0 1 0\n"
            )

            with self.assertRaisesRegex(ValueError, "pose/image count mismatch"):
                KittiSequence(root, "00")


if __name__ == "__main__":
    unittest.main()
