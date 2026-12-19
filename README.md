# Classical vs. Learned Features for Monocular Visual Odometry

A small, reproducible study of how much the feature front end affects drift in
monocular visual odometry. The back end is fixed (essential matrix + RANSAC +
pose recovery, no loop closure or bundle adjustment), and only the features
change: ORB, SIFT, AKAZE, SuperPoint + LightGlue, and SIFT + LightGlue.

Experiments:
- Clean KITTI odometry (sequences 00, 01, 05; first 300 frames)
- Synthetic degradations on KITTI (blur, darkness, noise, fog)
- A real snowy recording from the 4Seasons dataset (exploratory)

Metrics: ATE and RPE (evo, Sim(3) alignment), runtime, failed frames, and
tracking-loss events.

This is a bounded course project (Robotics Vision), not a new method. Each
step's translation scale is taken from ground truth, so errors mainly reflect
rotation and direction. See REPORT.md for results and limitations.

This project compares `orb`, `sift`, `akaze`, `superpoint_lightglue`, and
`sift_lightglue` in a fixed monocular VO pipeline:

1. Frame-to-frame feature matches.
2. Essential matrix with RANSAC and `recoverPose`.
3. Ground-truth step length (`--scale gt`) for controlled direction/rotation
   comparison.
4. ATE/RPE from `evo`; no loop closure or bundle adjustment.

The GT step-length mode is a deliberate limitation: monocular translation
scale is supplied at every step, so the results do not measure scale recovery.
Sim(3) alignment cannot remove per-step scale errors.

## Environment and smoke test

Use the existing project environment and OpenCV 4.x:

```bash
source .venv/bin/activate
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'AKAZE_create'))"
python tests/synthetic_smoke_test.py
```

Dependencies are listed in `requirements.txt`; LightGlue is installed from
`https://github.com/cvg/LightGlue`. Its pretrained model weights are fetched
automatically on first learned-front-end initialization and cached by Torch.
Do not install or upgrade packages just to run an experiment if the existing
environment works.

## Dataset availability and ground truth

### KITTI

`KittiSequence` accepts either `<root>/sequences/<seq>` or
`<root>/dataset/sequences/<seq>`. In this workspace, images and per-sequence
calibration are under `kitti_odometry_gray/dataset/sequences/`; the added
standard calibration set is under `data_odometry_calib/sequences/`, and
ground-truth files are under `data_odometry_poses/poses/`. The loader finds
these sibling folders and checks image/timestamp/pose counts. Matching
ground-truth and image sequences are 00-07, 09, and 10; pose file 08 has no
corresponding image sequence here.

```bash
# Bounded clean baseline: first 300 frames of urban 00/05 and highway 01
python -m vo.batch --dataset kitti --root kitti_odometry_gray \
  --seqs 00 01 05 --max_frames 300 --scale gt --device mps \
  --out results/e1_kitti_300_mps

# Full selected routes are longer and need approval before running.
```

The batch runner marks jobs blocked when GT poses are missing. Do not
substitute `--scale unit` for the controlled study.

The bounded KITTI results and route-specific analysis are in
`results/e1_kitti_300_mps/` and `figures/e1_kitti_300/`. The generated summary
reports means and sample standard deviations across sequences; with only one
run per sequence, this spread is route-to-route variation, not repeatability.

### 4Seasons winter

The loader uses the UNDISTORTED `undistorted_images/cam0` images and
`calibration/undistorted_calib_0.txt`. It reads camera timestamps from
`times.txt` and uses only images whose nanosecond timestamps exactly match
globally optimized keyframes in
`4Seasons-Winter-ReferencePoints/GNSSPoses.txt`. This gives about 10 Hz with
native variable intervals; it intentionally uses `--stride 1`, rather than
interpolating poses or applying a fixed stride of 3. The dataset's
`result.txt` contains unoptimized per-frame VIO and is not treated as GT.

The dataset documentation defines the 7DoF keyframe pose scale and the
coordinate transforms. The loader converts the camera-to-world poses to local
GPS/ENU using `inverse(transform_w_gpsw) @ transform_S_AS`, and multiplies
each pose translation by its GNSS scale. The global ENU-to-ECEF rigid
transform is omitted because it does not affect relative trajectory metrics.
These are already camera-to-world poses, so no camera/IMU extrinsic is added.
The evaluation plot uses ENU x-y; KITTI retains x-z.

Reference documentation:

- [Official 4Seasons dataset page](https://cvg.cit.tum.de/data/datasets/4seasons-dataset)
- [4Seasons dataset structure](https://www.4seasons-dataset.com/documentation)
- Wenzel et al., [4Seasons: A Cross-Season Dataset for Multi-Weather SLAM in
  Autonomous Driving](https://arxiv.org/abs/2009.06364), GCPR 2020.

Run one small 4Seasons check:

```bash
python run_experiment.py --dataset 4seasons --root . --seq snow \
  --frontend orb --max_frames 100 --stride 1 --out results
```

## Batch experiments

`vo.batch` uses the same pipeline settings for every front end, resumes by
skipping completed runs, logs failed/blocked jobs, and incrementally writes
one `results.csv`:

```bash
# Initial 100-pose check across all five front ends (CPU)
python -m vo.batch --dataset 4seasons --root . --seqs snow \
  --max_frames 100 --stride 1 --scale gt --device cpu \
  --out results/e3_snow_100_cpu

# Scale up after reviewing the initial results and timing
python -m vo.batch --dataset 4seasons --root . --seqs snow \
  --max_frames 500 --stride 1 --scale gt --device mps \
  --out results/e3_snow_500_mps

# Larger bounded subset
python -m vo.batch --dataset 4seasons --root . --seqs snow \
  --max_frames 2000 --stride 1 --scale gt --device mps \
  --out results/e3_snow_2000_mps

# Rebuild the summary CSV and figures from that result table
python -m vo.analyze --results-csv results/e3_snow_2000_mps/results.csv \
  --out figures
```

The initial reduced stress grid covered KITTI 00 (urban) and 01 (highway),
100 frames each, all five front ends, and levels 0, 0.4, and 0.8. All 120
jobs completed in 20m16.62s. A 60-job sequence-05 extension uses the same
protocol below; all 180 combined stress runs completed.

```bash
python -m vo.batch --dataset kitti --root kitti_odometry_gray \
  --seqs 00 01 --max_frames 100 --stride 1 --scale gt --device mps \
  --degradations blur dark noise fog --levels 0 0.4 0.8 \
  --out results/e2_kitti_stress_100_l0_04_08_mps

python -m vo.analyze \
  --results-csv results/e1_kitti_300_mps/results.csv \
               results/e2_kitti_stress_100_l0_04_08_mps/results.csv \
  --out figures/e2_kitti_stress
```

The degradation functions and parameter definitions are in `vo/degrade.py`.
The original two-route [stress plot](figures/e2_kitti_stress/ate_vs_degradation.png),
[stress summary table](figures/e2_kitti_stress/stress_summary.csv), and
[lowest-loss-level table](figures/e2_kitti_stress/failure_thresholds.csv)
cover only sequences 00/01. The combined three-route outputs are documented
below. Levels 0.2 and 0.6 and sequence lengths beyond 100 frames were not
tested.

The added KITTI 05 stress batch is split by degradation so each resumable
chunk stays short. Run the following sequentially; check thermal status
before every chunk and wait at least five minutes between chunks. If the
system reports throttling, pause longer before continuing:

```bash
pmset -g therm
python -m vo.batch --dataset kitti --root kitti_odometry_gray \
  --seqs 05 --max_frames 100 --stride 1 --scale gt --device mps \
  --degradations blur --levels 0 0.4 0.8 \
  --out results/e2_kitti_stress_05_100_mps
sleep 300
pmset -g therm
python -m vo.batch --dataset kitti --root kitti_odometry_gray \
  --seqs 05 --max_frames 100 --stride 1 --scale gt --device mps \
  --degradations dark --levels 0 0.4 0.8 \
  --out results/e2_kitti_stress_05_100_mps
sleep 300
pmset -g therm
python -m vo.batch --dataset kitti --root kitti_odometry_gray \
  --seqs 05 --max_frames 100 --stride 1 --scale gt --device mps \
  --degradations noise --levels 0 0.4 0.8 \
  --out results/e2_kitti_stress_05_100_mps
sleep 300
pmset -g therm
python -m vo.batch --dataset kitti --root kitti_odometry_gray \
  --seqs 05 --max_frames 100 --stride 1 --scale gt --device mps \
  --degradations fog --levels 0 0.4 0.8 \
  --out results/e2_kitti_stress_05_100_mps
```

After all four chunks, regenerate the combined clean/stress analysis using
the clean KITTI E1 table and both E2 tables:

```bash
python -m vo.analyze \
  --results-csv results/e1_kitti_300_mps/results.csv \
               results/e2_kitti_stress_100_l0_04_08_mps/results.csv \
               results/e2_kitti_stress_05_100_mps/results.csv \
  --out figures/e2_kitti_stress_combined
```

The combined plots and tables are under `figures/e2_kitti_stress_combined/`.
Sequence 00's 100-frame prefix has NaN RPE because its 84.13 m path is below
evo's 90 m lower tolerance for a 100 m delta; sequence 05's 92.98 m prefix
falls inside that tolerance, so its 60 RPE results are finite.

Reproduce the offline stationary-start counts (A2) and per-route ATE ranks
(A7) from the saved runs; this reads existing GT/result files and does not
rerun VO:

```bash
python -m vo.study_analysis \
  --kitti-results-csv results/e1_kitti_300_mps/results.csv \
  --snow-results-csv results/e3_snow_2000_mps/results.csv \
  --dataset-root . --out-dir figures
```

Defaults held fixed by the runner: 3,000 keypoints, RANSAC settings in
`vo/geometry.py`, 15 minimum pose inliers, and lost tracking after 5
consecutive frames below that inlier threshold. The first lost step and every
failed frame are reported. Degenerate trajectories must be treated as
failures, not assigned a fabricated ATE.

