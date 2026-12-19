"""Run one experiment: one front end, one sequence, one degradation setting.

KITTI example:
  python run_experiment.py --dataset kitti --root /path/to/dataset --seq 00 \
      --frontend orb --stride 1 --max_frames 300
"""
import argparse
import json
import os

import pandas as pd

from vo.datasets import load_sequence
from vo.degrade import KINDS
from vo.evaluate import evaluate
from vo.frontends import ALL_FRONTENDS, make_frontend
from vo.pipeline import run_vo


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", default="kitti", choices=["kitti", "4seasons"])
    a.add_argument("--root", required=True)
    a.add_argument("--seq", default="00")
    a.add_argument("--frontend", default="orb", choices=ALL_FRONTENDS)
    a.add_argument("--stride", type=int, default=1)
    a.add_argument("--max_frames", type=int, default=None)
    a.add_argument("--degrade", default="none", choices=KINDS)
    a.add_argument("--level", type=float, default=0.0)
    a.add_argument("--scale", default="gt", choices=["gt", "unit"])
    a.add_argument("--n_features", type=int, default=3000)
    a.add_argument("--min_inliers", type=int, default=15)
    a.add_argument("--lost_after", type=int, default=5)
    a.add_argument("--device", default="cpu", help="cpu or mps (test mps carefully)")
    a.add_argument("--out", default="results")
    a.add_argument("--no_sim3", action="store_true", help="use SE(3) alignment instead of Sim(3)")
    a.add_argument("--rpe_delta", type=float, default=100.0, help="RPE segment length in metres")
    a.add_argument("--plot_plane", default=None, choices=["xz", "xy", "yz"])
    args = a.parse_args()

    seq = load_sequence(args.dataset, args.root, args.seq)
    fe = make_frontend(args.frontend, args.n_features, args.device)
    name = f"{args.dataset}_{args.seq}_{args.frontend}_{args.degrade}{args.level:g}_s{args.stride}"
    out_dir = os.path.join(args.out, name)

    res = run_vo(seq, fe, args.stride, args.max_frames, args.scale, args.degrade, args.level,
                 args.min_inliers, args.lost_after)
    plot_plane = args.plot_plane or ("xy" if args.dataset == "4seasons" else "xz")
    plane = {"xz": (0, 2), "xy": (0, 1), "yz": (1, 2)}[plot_plane]
    gt = seq.gt[res["idxs"]]
    tracking_started = any(row["failed"] == 0 for row in res["rows"])
    metrics_out = evaluate(res["poses"], gt, seq.timestamps[res["idxs"]], out_dir,
                           sim3=not args.no_sim3, rpe_delta_m=args.rpe_delta, plane=plane,
                           tracking_started=tracking_started)

    df = pd.DataFrame(res["rows"], columns=[
        "frame", "n_matches", "n_ransac_inliers", "n_pose_inliers", "failed",
        "t_extract", "t_match", "t_total",
    ])
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "per_frame.csv"), index=False)
    mean_inliers = float(df.n_pose_inliers.mean()) if not df.empty else float("nan")
    mean_ms = float(df.t_total.mean() * 1000) if not df.empty else float("nan")
    summary = dict(run=name, frames=len(res["idxs"]), first_lost_step=res["first_lost"],
                   tracking_started=tracking_started, n_failed_frames=int(df.failed.sum()),
                   mean_inliers=mean_inliers, mean_ms_per_frame=mean_ms, **metrics_out)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
