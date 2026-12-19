"""Reproduce the snow motion-start and cross-route ATE rank summaries."""
import argparse
import csv
import shlex
from pathlib import Path

import numpy as np

from .datasets import load_sequence
from .frontends import ALL_FRONTENDS


def _read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _run_directory(row):
    command = shlex.split(row["command"])
    output_root = Path(command[command.index("--out") + 1])
    run_name = (
        f"{row['dataset']}_{row['sequence']}_{row['frontend']}_"
        f"{row['degradation']}{float(row['level']):g}_s{row['stride']}"
    )
    return output_root / run_name


def _motion_summary(results_csv, dataset_root, output_csv, threshold_m=0.05):
    rows = [
        row for row in _read_rows(results_csv)
        if row.get("status") == "complete"
        and row.get("dataset") == "4seasons"
        and row.get("sequence") == "snow"
        and row.get("degradation") == "none"
        and float(row.get("level", "nan")) == 0.0
    ]
    if len(rows) != len(ALL_FRONTENDS):
        raise ValueError(f"expected {len(ALL_FRONTENDS)} clean snow runs, found {len(rows)}")

    frame_count = int(rows[0]["frames"])
    sequence = load_sequence("4seasons", dataset_root, "snow")
    step_lengths = np.linalg.norm(
        np.diff(sequence.gt[:frame_count, :3, 3], axis=0), axis=1
    )
    motion_candidates = np.flatnonzero(step_lengths > threshold_m)
    if not len(motion_candidates):
        raise ValueError(f"no GT step exceeds the {threshold_m:g} m motion threshold")
    motion_start_frame = int(motion_candidates[0] + 1)

    output_rows = []
    for row in rows:
        per_frame_path = _run_directory(row) / "per_frame.csv"
        per_frame = _read_rows(per_frame_path)
        frame_indices = [int(item["frame"]) for item in per_frame]
        failed = [int(item["failed"]) for item in per_frame]
        if not frame_indices or any(
            right - left != 1 for left, right in zip(frame_indices, frame_indices[1:])
        ):
            raise ValueError(f"per-frame indices are missing or non-contiguous in {per_frame_path}")
        if sum(failed) != int(row["n_failed_frames"]):
            raise ValueError(f"failed-frame count disagrees with batch summary for {row['frontend']}")

        before = sum(
            is_failed for frame, is_failed in zip(frame_indices, failed)
            if frame < motion_start_frame
        )
        after = sum(
            is_failed for frame, is_failed in zip(frame_indices, failed)
            if frame >= motion_start_frame
        )
        lost_after = any(
            all(failed[index:index + 5])
            and frame_indices[index] >= motion_start_frame
            and frame_indices[index + 4] - frame_indices[index] == 4
            for index in range(len(failed) - 4)
        )
        output_rows.append({
            "frontend": row["frontend"],
            "motion_threshold_m": threshold_m,
            "motion_start_step": motion_start_frame,
            "motion_start_gt_step_m": step_lengths[motion_start_frame - 1],
            "failures_before_motion": before,
            "failures_after_motion": after,
            "lost_event_after_motion": lost_after,
        })

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    return output_rows


def _rank_items(rows):
    values = [(row["frontend"], float(row["ate_rmse_m"])) for row in rows]
    if len(values) != len(ALL_FRONTENDS) or any(not np.isfinite(value) for _, value in values):
        raise ValueError("each route needs one finite clean ATE for every front end")
    ordered = sorted(values, key=lambda item: item[1])
    ranks = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        average_rank = ((start + 1) + end) / 2
        for frontend, _ in ordered[start:end]:
            ranks[frontend] = average_rank
        start = end
    return dict(values), ranks


def _route_rankings(kitti_csv, snow_csv, output_csv):
    kitti_rows = [
        row for row in _read_rows(kitti_csv)
        if row.get("status") == "complete"
        and row.get("degradation") == "none"
        and float(row.get("level", "nan")) == 0.0
    ]
    snow_rows = [
        row for row in _read_rows(snow_csv)
        if row.get("status") == "complete"
        and row.get("dataset") == "4seasons"
        and row.get("degradation") == "none"
        and float(row.get("level", "nan")) == 0.0
    ]
    routes = {
        sequence: [row for row in kitti_rows if row.get("sequence") == sequence]
        for sequence in ("00", "01", "05")
    }
    routes["snow"] = snow_rows
    route_values, route_ranks = {}, {}
    for route, rows in routes.items():
        route_values[route], route_ranks[route] = _rank_items(rows)

    output_rows = []
    for frontend in ALL_FRONTENDS:
        row = {"frontend": frontend}
        ranks = []
        for route, label in (("00", "kitti_00"), ("01", "kitti_01"),
                             ("05", "kitti_05"), ("snow", "snow")):
            row[f"ate_{label}_m"] = route_values[route][frontend]
            row[f"rank_{label}"] = route_ranks[route][frontend]
            ranks.append(route_ranks[route][frontend])
        row["mean_rank"] = float(np.mean(ranks))
        output_rows.append(row)

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    return output_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-results-csv", required=True)
    parser.add_argument("--snow-results-csv", required=True)
    parser.add_argument("--dataset-root", default=".")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    output_dir = Path(args.out_dir)
    motion_rows = _motion_summary(
        args.snow_results_csv,
        args.dataset_root,
        output_dir / "snow_motion_failure_counts.csv",
    )
    rank_rows = _route_rankings(
        args.kitti_results_csv,
        args.snow_results_csv,
        output_dir / "ate_ranks_by_route.csv",
    )
    print(f"Motion start: step {motion_rows[0]['motion_start_step']} "
          f"(GT displacement {motion_rows[0]['motion_start_gt_step_m']:.6f} m)")
    for row in motion_rows:
        print(
            f"{row['frontend']}: before={row['failures_before_motion']}, "
            f"after={row['failures_after_motion']}, "
            f"lost_after={row['lost_event_after_motion']}"
        )
    rank_summary = ", ".join(
        f"{row['frontend']}={row['mean_rank']:.2f}" for row in rank_rows
    )
    print(f"Mean ATE ranks: {rank_summary}")
    print(f"Wrote {output_dir / 'snow_motion_failure_counts.csv'}")
    print(f"Wrote {output_dir / 'ate_ranks_by_route.csv'}")


if __name__ == "__main__":
    main()
