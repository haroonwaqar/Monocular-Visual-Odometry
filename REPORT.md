# How Much Do Environment Conditions Matter?
## Classical vs. Learned Features for Monocular Visual Odometry on KITTI and Real Snow Datasets

## Introduction

This report summarizes a bounded comparison of five feature front ends for
monocular visual odometry (VO): ORB, SIFT, AKAZE, SuperPoint+LightGlue, and
SIFT+LightGlue. The geometric backend is held fixed so the experiments can
focus on how feature detection and matching affect trajectory error and
tracking continuity. Evaluation covers short clean KITTI prefixes, a
synthetic degradation grid, and one real winter recording from 4Seasons.
Because ground-truth step length is supplied at every frame pair and the
datasets are sampled only partially, the results describe this experiment;
they are not a general benchmark of monocular scale recovery or weather
robustness.

## Status and scope

This is a **completed bounded validation**, not a full answer to all three
research questions. It includes a clean baseline on the first 300 frames of
KITTI sequences 00, 01, and 05, a 180-run synthetic stress grid on their
first 100 frames, and a 2,000-keyframe 4Seasons winter run. The selected
KITTI prefixes include two urban routes (00 and 05) and one highway route
(01).

The KITTI clean comparison took 7m21.673s. A reduced E2 grid on sequences
00/01 (100 frames, levels 0/0.4/0.8) completed 120 runs in 20m16.623s; a
60-run sequence-05 extension completed the full 180-run grid. Full-route
KITTI and longer 4Seasons runs have not been run.

## Method and setup

The back end is held fixed: frame-to-frame matches, essential matrix with
RANSAC, and `recoverPose`; there is no loop closure or bundle adjustment.
The compared front ends are ORB, SIFT, AKAZE, SuperPoint+LightGlue, and
SIFT+LightGlue. Every run used a 3,000-keypoint budget, the same RANSAC
settings, a 15-pose-inlier threshold, and the same lost-event rule of five
consecutive frames below that threshold.

For 4Seasons, the loader uses the UNDISTORTED left camera and
`undistorted_calib_0.txt`. `GNSSPoses.txt` supplies globally optimized 7DoF
poses only at keyframe timestamps; those nanosecond timestamps exactly match
cam0 image filenames. Following the dataset's documented transform chain,
camera-to-world poses were converted to local GPS/ENU with
`inverse(transform_w_gpsw) @ transform_S_AS`, and each translation was scaled
by its GNSS scale. The global ENU-to-ECEF rigid transform was omitted. The
unoptimized per-frame `result.txt` poses were not used as ground truth.

For KITTI, the sequence-local P0 calibration is used; its P0 values match the
added `data_odometry_calib/sequences/` files. Standard camera-to-world poses
are loaded from the sibling `data_odometry_poses/poses/` directory. Pose and
timestamp counts are checked against image counts.

The keyframe times are irregular (median interval 0.0990002 s, maximum
2.6730068 s). To avoid fabricating/interpolating GT across those gaps, the
analysis uses exact pose-labelled images at their native intervals (`stride=1`)
rather than a fixed image stride of 3. This sampling choice was made after
checking the file formats and with the user's approval.

Translation step lengths come from GT (`--scale gt`), followed by Sim(3)
alignment for ATE. This isolates direction/rotation effects but supplies
monocular scale at every step; it does not measure scale recovery. RPE uses
the unaligned trajectory and the default 100 m segment length. Batches used
`--device mps` at the user's request, but ORB/SIFT/AKAZE ran through OpenCV
on CPU while the learned front ends ran on the Mac GPU (MPS). Consequently,
the reported runtimes are **not like-for-like** and must not be used to rank
front ends by speed. Separate short learned-device checks compared CPU and
MPS.

The available 4Seasons data is one winter recording,
`office_loop_5_train (winter, cloudy/snowy, afternoon)`, identified for this project. Only its first 2,000 keyframes were evaluated. No sunny recording of the same route is available,
so the result cannot isolate a snow or weather effect.

## Results: KITTI clean prefixes, first 300 frames

The batch contains 15 successful runs: all five front ends on each of
sequences 00, 01, and 05. Route-level means and sample standard deviations
below are across the three sequences (not repeated runs on the same route).
Each run covered 300 poses; path lengths were 216.233 m (00), 644.242 m
(01), and 231.273 m (05).

| Front end | ATE RMSE (m) | RPE translation RMSE (m) | RPE rotation RMSE (deg) | Mean runtime (ms/frame) | Mean failed frames/run |
|---|---:|---:|---:|---:|---:|
| ORB | 4.19694 ± 1.49566 | 7.49237 ± 3.25388 | 8.30216 ± 3.87345 | 13.15 ± 0.93 | 0.00 |
| SIFT | **0.48832 ± 0.26060** | **1.10367 ± 0.22275** | **1.50553 ± 0.21796** | 36.86 ± 3.08 | 0.00 |
| AKAZE | 0.91038 ± 0.86067 | 1.86202 ± 0.88283 | 1.76023 ± 0.46855 | 30.22 ± 1.05 | 0.33 |
| SuperPoint+LightGlue | 1.28828 ± 1.09048 | 1.77419 ± 0.67317 | 2.20533 ± 0.60012 | 117.87 ± 10.29 | 0.00 |
| SIFT+LightGlue | 0.82622 ± 0.64953 | 1.10908 ± 0.16472 | 1.88971 ± 0.59292 | 227.61 ± 15.77 | 0.00 |

Best ATE varied across route prefixes: SIFT on 00 (0.22129 m) and 01
(0.74198 m), and AKAZE on 05 (0.37216 m). The 05 ATE is close to
SIFT+LightGlue (0.38513 m). These first-300-frame comparisons do not represent
the full routes. Runtime values above are descriptive only: classical
front ends ran on CPU and learned front ends on MPS, so they are not a fair
speed comparison.

Figures and tables:

- [KITTI ATE by front end](figures/e1_kitti_300/ate_clean.png)
- [KITTI runtime](figures/e1_kitti_300/runtime_clean.png)
- [KITTI route overlays](figures/e1_kitti_300/trajectory_overlays.png)
- [KITTI result summary CSV](figures/e1_kitti_300/analysis_summary.csv)
- [Full KITTI batch table](results/e1_kitti_300_mps/results.csv)

## Results: reduced KITTI degradation grid

The combined grid covers KITTI 00 and 05 (urban prefixes) and 01 (highway),
the first 100 frames of each, all five front ends, and blur/dark/noise/fog at
levels 0, 0.4, and 0.8: 180 runs total. All 180 completed with finite ATE;
none was a never-started trajectory. The per-frame logs contain 12 distinct
loss streaks (each contiguous block of at least five failed steps counted
once), across five runs, and 210 failed frames total. All 12 streaks are on
sequence 01 at level 0.8; sequence 05 added no loss streak.

The first tested level with a loss streak was 0.8 in every affected
front-end/degradation combination; `None` means no loss streak at any tested
level. Counts in parentheses are distinct failure streaks, not the number
of run summaries with a first-loss record.

| Front end | Blur | Dark | Noise | Fog | Streaks |
|---|---|---|---|---|---:|
| ORB | 0.8 (01) | None | None | None | 1 |
| SIFT | None | 0.8 (01) | None | None | 3 |
| AKAZE | 0.8 (01) | 0.8 (01) | None | 0.8 (01) | 8 |
| SuperPoint+LightGlue | None | None | None | None | 0 |
| SIFT+LightGlue | None | None | None | None | 0 |

The 12 streaks are: ORB/blur (1), SIFT/dark (3), AKAZE/blur (1),
AKAZE/dark (3), and AKAZE/fog (4), all on sequence 01 at 0.8. The batch
summary stores only each run's first lost step, so the distinct streak count
was recomputed from contiguous `failed` runs in the saved `per_frame.csv`
files.

These are the lowest **sampled** levels with loss, not exact failure
thresholds: levels 0.2 and 0.6 were not run. At level 0.8, the largest
route-averaged ATEs were AKAZE under dark (11.3826 ± 13.3878 m) and fog
(5.7525 ± 8.1493 m), and ORB under blur (2.4439 ± 2.5679 m). The large
between-route spread reflects sequence-01 failures; it is not repeat-run
variability.

RPE uses a 100 m delta with evo's 10% distance tolerance. Sequence 00's
first-100-frame path is 84.13 m, below the 90 m lower tolerance bound, so
RPE is NaN for its 60 runs. Sequence 05's prefix is 92.98 m and does produce
finite RPE for all 60 runs: its distance falls within the accepted 90–110 m
range. Sequence 01's 60 runs also have finite RPE. Thus combined E2 RPE
summaries use sequences 01 and 05, not 00.

E2 outputs:

- [Combined ATE vs. degradation figure](figures/e2_kitti_stress_combined/ate_vs_degradation.png)
- [Combined stress means/spread and per-condition failure counts](figures/e2_kitti_stress_combined/stress_summary.csv)
- [Combined lowest sampled loss levels](figures/e2_kitti_stress_combined/failure_thresholds.csv)
- [Original 00/01 results](results/e2_kitti_stress_100_l0_04_08_mps/results.csv)
- [New sequence-05 results](results/e2_kitti_stress_05_100_mps/results.csv)

## Results: 4Seasons winter, first 2,000 keyframes

All rows below are single runs on one partial sequence. The path length for
this segment is 1,757.4430 m. There is only one sequence/run per front end, so
between-sequence spread is **not estimable**; the generated summary records
standard deviations as NaN rather than implying zero spread.

| Front end | ATE RMSE (m) | RPE translation RMSE (m) | RPE rotation RMSE (deg) | Mean runtime (ms/frame) | Failed frames | First lost step |
|---|---:|---:|---:|---:|---:|---:|
| ORB | 21.8518 | 2.61185 | 3.74508 | 9.67 | 11 | 5 |
| SIFT | **2.89144** | **0.780142** | **1.30997** | 22.88 | 12 | 5 |
| AKAZE | 17.2878 | 1.83106 | 2.69623 | 18.90 | 14 | 5 |
| SuperPoint+LightGlue | 10.9495 | 1.62618 | 2.21168 | 184.88 | **10** | 5 |
| SIFT+LightGlue | 9.90868 | 1.03648 | 1.87917 | 301.06 | 13 | 5 |

`Failed frames` counts individual pose steps below the threshold or with no
accepted pose. `First lost step` records the first occurrence of five
consecutive failures; it does **not** mean the tracker never recovered. Each
2,000-pose run eventually accepted poses, and each had 10–14 failed steps.
NaN ATE/RPE or a run with no accepted pose is treated as a tracking failure,
not silently dropped. In this batch, all ATE/RPE values are finite.

The common first lost step is explained by the sequence start: the first five
GT translation steps are only about 0.1–0.8 mm each. Using a 0.05 m
threshold, the first GT step that counts as motion is step 14 (0.115565 m).
The shared “first lost step = 5” therefore occurs before motion and is not a
useful discriminator on this subset. The offline per-frame reanalysis below
counts failures on either side of that motion start; a post-motion lost event
requires five consecutive failed steps all at or after step 14.

| Front end | Failed frames before motion | Failed frames after motion | Any 5-failure lost event after motion? |
|---|---:|---:|---|
| ORB | 11 | 0 | No |
| SIFT | 12 | 0 | No |
| AKAZE | 13 | 1 | No |
| SuperPoint+LightGlue | 10 | 0 | No |
| SIFT+LightGlue | 13 | 0 | No |

This is a post-processing result from the saved 2,000-keyframe per-frame
logs and GT, not a VO rerun. The detailed table is
[snow_motion_failure_counts.csv](figures/snow_motion_failure_counts.csv).

The 4Seasons trajectory overlays show the aligned estimates against GT:

- [Snow ATE by front end](figures/ate_clean.png)
- [Snow ATE vs. degradation level (clean level only)](figures/ate_vs_degradation.png)
- [Snow runtime by front end](figures/runtime_clean.png)
- [Snow trajectory overlays](figures/trajectory_overlays.png)
- [Summary CSV, including run and sequence counts](figures/analysis_summary.csv)
- [Full batch result table](results/e3_snow_2000_mps/results.csv)

The snow degradation plot contains only the unmodified level-0 condition;
progressive degradation results are the separate KITTI E2 grid above.

## Per-route ATE rankings

Ranks are ascending by ATE within each saved clean run (1 = lowest ATE).
They compare the first 300 frames of each KITTI route with the first 2,000
snow keyframes; the mean rank is an unweighted mean across these four
different prefixes, not an aggregate trajectory metric.

| Front end | KITTI 00 | KITTI 01 | KITTI 05 | Snow | Mean rank |
|---|---:|---:|---:|---:|---:|
| ORB | 5 | 5 | 5 | 5 | 5.00 |
| SIFT | **1** | **1** | 3 | **1** | **1.50** |
| AKAZE | 2 | 3 | **1** | 4 | 2.50 |
| SuperPoint+LightGlue | 4 | 4 | 4 | 3 | 3.75 |
| SIFT+LightGlue | 3 | 2 | 2 | 2 | 2.25 |

The ATE inputs and ranks are preserved in
[ate_ranks_by_route.csv](figures/ate_ranks_by_route.csv).

## Learned front-end device check

Both LightGlue variants were run twice on CPU and twice on MPS using the same
30-keyframe segment. Repeated metrics were identical per device. CPU and MPS
had the same failed-frame counts, and MPS was faster, but ATE differed
systematically: SuperPoint+LightGlue was 0.0288333 m on CPU and 0.0257420 m
on MPS; SIFT+LightGlue was 0.0145294 m and 0.0216417 m, respectively. These
short runs cover 5.3125 m, so their 100 m RPE values are NaN. The small
repeatable device differences are reported as a limitation; the user chose
MPS for the bounded batch.

The learned models downloaded their official pretrained weights (4.96 MB,
45.3 MB, and 45.4 MB) into Torch's external cache. No dataset was downloaded.

## Answers to the research questions

### RQ1 — Does LightGlue on SIFT reduce drift?

**There is no clear KITTI benefit from adding LightGlue to SIFT.** Across
the three clean KITTI prefixes, SIFT's mean ATE is 0.49 ± 0.26 m and
SIFT+LightGlue's is 0.83 ± 0.65 m; these spreads overlap, and their mean
RPE translation errors are nearly identical (1.10 m vs. 1.11 m). The ATE
means alone do not establish that LightGlue is worse. On the separate
2,000-keyframe snow run, SIFT has lower ATE and both RPE measures than
SIFT+LightGlue, but this is one run on one partial sequence and cannot
establish a general ranking.

### RQ2 — Does the best front end change by route or condition?

**The clean KITTI route prefixes show some ranking variation, but the
4Seasons run does not establish a snow effect.** SIFT has the lowest ATE on
KITTI 00 and 01, while AKAZE has the lowest on 05 (closely followed by
SIFT+LightGlue). No usable sunny recording of the same 4Seasons route is
available, so snow effects cannot be separated from dataset and camera
differences. Treat the single partial snow run as an exploratory real-world
test, not evidence that snow caused a change in performance.

### RQ3 — Which front end loses tracking first under progressive degradation?

**Suggestive only, not proof of robustness.** The three-sequence grid has 12
distinct failure streaks across five runs, all at sampled level 0.8 on KITTI
01: ORB under blur (1 streak), SIFT under dark (3), and AKAZE under blur
(1), dark (3), and fog (4). The new sequence-05 batch had no loss streaks;
neither learned front end had one anywhere in this grid. No streak occurred
at levels 0 or 0.4. The small number of affected runs, coarse sampled levels,
single run per condition, and 100-frame prefixes are not evidence of general
robustness or exact failure thresholds.

### Did the Nagy & Hollosi ranking hold?

The brief reports that Nagy & Hollosi found SIFT+LightGlue best on clear
daytime KITTI and indoor EuRoC. In both the bounded KITTI prefixes and the
4Seasons winter segment, classical SIFT has the lowest mean/overall ATE; on
KITTI, SIFT+LightGlue has nearly the same mean RPE translation error. Its
observed runtime is higher, but the CPU/MPS split makes that comparison
non-like-for-like. Their reported ranking is **not reproduced in these
bounded runs**. These experiments are not a like-for-like replication and
cannot show that their broader ranking fails under all conditions.

## Limitations

- KITTI clean results use only the first 300 frames of sequences 00, 01, and
  05. The stress grid uses only the first 100 frames of 00, 01, and 05 and
  only levels 0, 0.4, and 0.8; levels 0.2 and 0.6 remain untested.
- Only one snowy recording is available; no sunny same-route sequence exists.
- Results cover 2,000 of 4,274 optimized 4Seasons keyframes, not the full
  recording; only one run per front end is included in the main table.
- Native keyframe sampling is irregular, with long gaps; dense GT was not
  interpolated. The sampling differs from a strict every-third-image stride.
- GT step scale is supplied at each step, so monocular scale recovery is not
  evaluated; Sim(3) alignment does not change this limitation.
- All methods' first snow lost-step declaration is at step 5, before motion
  begins; none has a five-failure streak after step 14.
- MPS and CPU produce small but repeatable numerical differences on the
  learned front ends.
- Fog was evaluated in the synthetic stress grid, but its model is a
  simplified uniform haze without a depth map.
- RPE uses a 100 m delta with 10% tolerance: a prefix below 90 m cannot
  report it, while the 92.98 m KITTI 05 prefix did produce finite RPE.
- Runtime measurements are not like-for-like: OpenCV classical features ran
  on CPU while learned features ran on MPS. Do not interpret them as a speed
  ranking.

## Key points for presentation slides

- SIFT+LightGlue shows no clear benefit over SIFT on the clean KITTI prefixes:
  mean ATE 0.83 ± 0.65 m vs. 0.49 ± 0.26 m (overlapping spreads), with
  nearly identical mean RPE translation (1.11 vs. 1.10 m).
- SIFT ranks best on KITTI 00/01 and the partial snow run; AKAZE ranks best
  on KITTI 05. These are short route prefixes, not full-route conclusions.
- Snow is an exploratory single partial-sequence result; without a sunny
  same-route recording, the effect of snow cannot be isolated.
- The snow run's five-frame loss events all begin before the first GT motion
  step above 0.05 m (step 14); no front end has a five-failure event after
  that point.
- The reduced stress grid recorded 12 distinct failure streaks across five
  runs, all on KITTI 01 at sampled level 0.8; sequence 05 had none. This is
  suggestive, not proof of robustness.
- Runtime figures are not a fair speed comparison: classical features ran
  on CPU and learned features on MPS.

## References

- Wenzel, P. et al. (2020). *4Seasons: A Cross-Season Dataset for Multi-Weather
  SLAM in Autonomous Driving*. GCPR 2020.
  [Paper](https://arxiv.org/abs/2009.06364) ·
  [official dataset page](https://cvg.cit.tum.de/data/datasets/4seasons-dataset) ·
  [dataset structure](https://www.4seasons-dataset.com/documentation).
- A. Nagy and J. Hollósi, “A Comparative Evaluation of Classical and Deep
  Learning-Based Visual Odometry Methods for Autonomous Vehicle Navigation,”
  *Engineering Proceedings*, vol. 113, no. 1, art. 16, 2025,
  doi: [10.3390/engproc2025113016](https://doi.org/10.3390/engproc2025113016).

## Conclusion

Within the tested prefixes, SIFT achieved the lowest mean ATE on clean KITTI
and on the single 4Seasons winter subset, while the best clean KITTI front
end varied by route. The stress grid recorded 12 distinct five-frame loss
streaks, all on KITTI sequence 01 at sampled level 0.8; neither
LightGlue-based front end had such a streak in this grid. These are
descriptive results, not statistically proven general conclusions. Only one
winter recording was evaluated, no sunny same-route comparison exists,
synthetic fog has no depth model, degradation levels were limited to 0, 0.4,
and 0.8, and GT step lengths were supplied. A broader paired-route study
with controlled hardware and monocular scale estimation is needed to
establish how environment conditions affect VO more generally.
