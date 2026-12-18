"""Summarize batch results and generate plots from completed run artifacts."""
import argparse
import copy
import csv
import math
import shlex
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evo.tools import file_interface

from .frontends import ALL_FRONTENDS


def _read_results(paths):
    rows = []
    for path in paths:
        with Path(path).open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    return rows


def _number(row, field):
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _has_loss_event(row):
    step = _number(row, "first_lost_step")
    return math.isfinite(step)


def _clean_rows(rows):
    return [
        row for row in rows
        if row.get("status") == "complete"
        and row.get("degradation") == "none"
        and _number(row, "level") == 0.0
    ]


def _mean_spread(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    spread = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    return float(np.mean(values)), spread


def _write_summary(rows, output):
    columns = (
        "frontend", "n_runs", "n_sequences",
        "ate_mean_m", "ate_sd_m", "rpe_trans_mean_m", "rpe_trans_sd_m",
        "rpe_rot_mean_deg", "rpe_rot_sd_deg", "runtime_mean_ms",
        "runtime_sd_ms", "mean_failed_frames", "runs_with_loss_event",
        "runs_with_nan_ate", "runs_never_started",
    )
    grouped = {
        frontend: [row for row in _clean_rows(rows) if row.get("frontend") == frontend]
        for frontend in ALL_FRONTENDS
    }
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for frontend, subset in grouped.items():
            if not subset:
                continue
            ate_mean, ate_sd = _mean_spread([_number(row, "ate_rmse_m") for row in subset])
            trans_mean, trans_sd = _mean_spread(
                [_number(row, "rpe_trans_rmse_m") for row in subset]
            )
            rot_mean, rot_sd = _mean_spread(
                [_number(row, "rpe_rot_rmse_deg") for row in subset]
            )
            runtime_mean, runtime_sd = _mean_spread(
                [_number(row, "mean_ms_per_frame") for row in subset]
            )
            failed_frames, _ = _mean_spread(
                [_number(row, "n_failed_frames") for row in subset]
            )
            writer.writerow({
                "frontend": frontend,
                "n_runs": len(subset),
                "n_sequences": len({row.get("sequence") for row in subset}),
                "ate_mean_m": ate_mean,
                "ate_sd_m": ate_sd,
                "rpe_trans_mean_m": trans_mean,
                "rpe_trans_sd_m": trans_sd,
                "rpe_rot_mean_deg": rot_mean,
                "rpe_rot_sd_deg": rot_sd,
                "runtime_mean_ms": runtime_mean,
                "runtime_sd_ms": runtime_sd,
                "mean_failed_frames": failed_frames,
                "runs_with_loss_event": sum(_has_loss_event(row) for row in subset),
                "runs_with_nan_ate": sum(not math.isfinite(_number(row, "ate_rmse_m")) for row in subset),
                "runs_never_started": sum(row.get("tracking_started") == "False" for row in subset),
            })


def _plot_clean(rows, output):
    clean = _clean_rows(rows)
    frontends = [name for name in ALL_FRONTENDS if any(r.get("frontend") == name for r in clean)]
    if not frontends:
        raise ValueError("the supplied result tables contain no completed clean runs")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = []
    for frontend in frontends:
        row = next(r for r in clean if r.get("frontend") == frontend)
        value = _number(row, "ate_rmse_m")
        values.append(value)
    bars = ax.bar(frontends, values, color=[f"C{i}" for i in range(len(frontends))])
    for bar, frontend in zip(bars, frontends):
        row = next(r for r in clean if r.get("frontend") == frontend)
        failed = int(_number(row, "n_failed_frames"))
        if _has_loss_event(row):
            bar.set_hatch("//")
        ax.annotate(
            f"{failed} failed frames",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8,
        )
    ax.set_ylabel("ATE RMSE (m)")
    ax.set_title("Clean snow subset: ATE by front end")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(Path(output) / "ate_clean.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for index, frontend in enumerate(frontends):
        subset = sorted(
            (row for row in rows
             if row.get("status") == "complete" and row.get("frontend") == frontend),
            key=lambda row: (_number(row, "level"), row.get("degradation", "")),
        )
        for row in subset:
            level = _number(row, "level")
            ate = _number(row, "ate_rmse_m")
            marker = "x" if _has_loss_event(row) or not math.isfinite(ate) else "o"
            if math.isfinite(ate):
                ax.scatter(level, ate, marker=marker, color=f"C{index}", s=40)
                ax.annotate(
                    f"{frontend}: {int(_number(row, 'n_failed_frames'))} fails",
                    (level, ate), xytext=(4, 3), textcoords="offset points", fontsize=7,
                )
    stress_kinds = {row.get("degradation") for row in rows if row.get("degradation") != "none"}
    title = "ATE vs. degradation (x = tracking-loss event)"
    if not stress_kinds:
        title += "\nOnly clean level 0 was run; stress sweep unavailable"
        ax.text(
            0.5, 0.95, "No progressive degradation runs",
            transform=ax.transAxes, ha="center", va="top", fontsize=10,
        )
    ax.set_xlabel("Degradation level")
    ax.set_ylabel("ATE RMSE (m)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(Path(output) / "ate_vs_degradation.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    runtimes = [
        _number(next(r for r in clean if r.get("frontend") == frontend), "mean_ms_per_frame")
        for frontend in frontends
    ]
    bars = ax.bar(frontends, runtimes, color=[f"C{i}" for i in range(len(frontends))])
    for bar, frontend in zip(bars, frontends):
        row = next(r for r in clean if r.get("frontend") == frontend)
        if _has_loss_event(row):
            bar.set_hatch("//")
    ax.set_ylabel("Mean per-frame runtime (ms)")
    ax.set_title("Clean snow subset: runtime by front end")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(Path(output) / "runtime_clean.png", dpi=150)
    plt.close(fig)


def _run_directory(row):
    command = shlex.split(row["command"])
    output_index = command.index("--out") + 1
    output_root = Path(command[output_index])
    run_name = (
        f"{row['dataset']}_{row['sequence']}_{row['frontend']}_"
        f"{row['degradation']}{float(row['level']):g}_s{row['stride']}"
    )
    return output_root / run_name


def _plot_trajectories(rows, output):
    clean = _clean_rows(rows)
    fig, ax = plt.subplots(figsize=(8, 6))
    reference = None
    for index, frontend in enumerate(ALL_FRONTENDS):
        match = next((row for row in clean if row.get("frontend") == frontend), None)
        if match is None:
            continue
        run_dir = _run_directory(match)
        ref = file_interface.read_tum_trajectory_file(str(run_dir / "gt.tum"))
        est = file_interface.read_tum_trajectory_file(str(run_dir / "est.tum"))
        aligned = copy.deepcopy(est)
        aligned.align(ref, correct_scale=True)
        if reference is None:
            reference = ref.positions_xyz
        positions = aligned.positions_xyz
        ax.plot(positions[:, 0], positions[:, 1], color=f"C{index}", label=frontend)
    if reference is None:
        raise ValueError("could not load trajectories for clean completed runs")
    ax.plot(reference[:, 0], reference[:, 1], "k--", linewidth=1.5, label="ground truth")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("ENU east (m)")
    ax.set_ylabel("ENU north (m)")
    ax.set_title("Aligned trajectory overlays (local ENU x-y)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(output) / "trajectory_overlays.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", nargs="+", required=True)
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    rows = _read_results(args.results_csv)
    if not rows:
        raise ValueError("the supplied result tables are empty")
    _write_summary(rows, output / "analysis_summary.csv")
    _plot_clean(rows, output)
    _plot_trajectories(rows, output)
    print(f"Analysis summary and figures written to {output.resolve()}")


if __name__ == "__main__":
    main()
