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


def _is_tracking_failure(row):
    return (
        row.get("status") != "complete"
        or row.get("tracking_started") == "False"
        or not math.isfinite(_number(row, "ate_rmse_m"))
        or _has_loss_event(row)
    )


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

    dataset = clean[0].get("dataset", "dataset")
    sequences = sorted({row.get("sequence", "") for row in clean})
    values, spreads = [], []
    for frontend in frontends:
        subset = [row for row in clean if row.get("frontend") == frontend]
        mean, spread = _mean_spread([_number(row, "ate_rmse_m") for row in subset])
        values.append(mean)
        spreads.append(spread)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(frontends, values, color=[f"C{i}" for i in range(len(frontends))])
    for index, (bar, frontend) in enumerate(zip(bars, frontends)):
        subset = [row for row in clean if row.get("frontend") == frontend]
        finite_spread = spreads[index]
        if math.isfinite(finite_spread):
            ax.errorbar(
                bar.get_x() + bar.get_width() / 2, values[index],
                yerr=finite_spread, color="black", capsize=3, linewidth=1,
            )
        if any(_is_tracking_failure(row) for row in subset):
            bar.set_hatch("//")
        failed_frames = np.mean([_number(row, "n_failed_frames") for row in subset])
        ax.annotate(
            f"{failed_frames:.1f} failed frames/run",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8,
        )
    ax.set_ylabel("ATE RMSE (m)")
    ax.set_title(f"Clean {dataset.upper()} ATE: mean across sequences {', '.join(sequences)}")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(Path(output) / "ate_clean.png", dpi=150)
    plt.close(fig)

    stress_kinds = sorted({
        row.get("degradation") for row in rows
        if row.get("degradation") not in (None, "", "none")
    })
    if stress_kinds:
        ncols = 2
        nrows = math.ceil(len(stress_kinds) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.2 * nrows), squeeze=False)
        for kind_index, kind in enumerate(stress_kinds):
            ax = axes.flat[kind_index]
            for frontend_index, frontend in enumerate(frontends):
                subset = [
                    row for row in rows
                    if row.get("status") == "complete"
                    and row.get("frontend") == frontend
                    and row.get("degradation") == kind
                ]
                levels = sorted({_number(row, "level") for row in subset})
                means, spreads, failures = [], [], []
                for level in levels:
                    level_rows = [row for row in subset if _number(row, "level") == level]
                    mean, spread = _mean_spread(
                        [_number(row, "ate_rmse_m") for row in level_rows]
                    )
                    means.append(mean)
                    spreads.append(spread)
                    failures.append(any(_is_tracking_failure(row) for row in level_rows))
                finite = np.isfinite(means)
                if finite.any():
                    finite_x = np.asarray(levels)[finite]
                    finite_y = np.asarray(means)[finite]
                    finite_spread = np.asarray(spreads)[finite]
                    yerr = np.where(np.isfinite(finite_spread), finite_spread, 0.0)
                    ax.errorbar(
                        finite_x, finite_y, yerr=yerr, marker="o",
                        color=f"C{frontend_index}", label=frontend, capsize=2,
                    )
                all_finite = [value for value in means if math.isfinite(value)]
                failure_y = max(all_finite) * 1.05 if all_finite else 1.0
                for level, mean, failed in zip(levels, means, failures):
                    if failed:
                        ax.scatter(
                            level, mean if math.isfinite(mean) else failure_y,
                            marker="x", color=f"C{frontend_index}", s=55, zorder=4,
                        )
            ax.set_title(kind)
            ax.set_xlabel("Degradation level")
            ax.set_ylabel("ATE RMSE (m)")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.25)
        for ax in axes.flat[len(stress_kinds):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle("ATE vs. degradation (x marks a lost or failed run)", y=1.01)
        fig.tight_layout()
    else:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.text(
            0.5, 0.5, "No progressive degradation runs",
            transform=ax.transAxes, ha="center", va="center", fontsize=12,
        )
        ax.set_title("ATE vs. degradation")
        ax.set_axis_off()
        fig.tight_layout()
    fig.savefig(Path(output) / "ate_vs_degradation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    runtimes = [
        _mean_spread([
            _number(row, "mean_ms_per_frame")
            for row in clean if row.get("frontend") == frontend
        ])
        for frontend in frontends
    ]
    runtime_means = [mean for mean, _ in runtimes]
    bars = ax.bar(frontends, runtime_means, color=[f"C{i}" for i in range(len(frontends))])
    for index, (bar, frontend) in enumerate(zip(bars, frontends)):
        spread = runtimes[index][1]
        if math.isfinite(spread):
            ax.errorbar(
                bar.get_x() + bar.get_width() / 2, runtime_means[index],
                yerr=spread, color="black", capsize=3, linewidth=1,
            )
        if any(_is_tracking_failure(row) for row in clean if row.get("frontend") == frontend):
            bar.set_hatch("//")
    ax.set_ylabel("Mean per-frame runtime (ms)")
    ax.set_title(f"Clean {dataset.upper()} runtime: mean across sequences")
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
    sequences = sorted({row.get("sequence") for row in clean})
    if not sequences:
        raise ValueError("could not load trajectories for clean completed runs")
    ncols = min(2, len(sequences))
    nrows = math.ceil(len(sequences) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows), squeeze=False)
    dataset = clean[0].get("dataset", "dataset")
    plane = (0, 2) if dataset == "kitti" else (0, 1)
    axis_labels = ("x (m)", "z (m)") if dataset == "kitti" else ("east (m)", "north (m)")
    for sequence, ax in zip(sequences, axes.flat):
        subset = [row for row in clean if row.get("sequence") == sequence]
        reference = None
        for index, frontend in enumerate(ALL_FRONTENDS):
            match = next((row for row in subset if row.get("frontend") == frontend), None)
            if match is None:
                continue
            run_dir = _run_directory(match)
            ref = file_interface.read_tum_trajectory_file(str(run_dir / "gt.tum"))
            est = file_interface.read_tum_trajectory_file(str(run_dir / "est.tum"))
            aligned = copy.deepcopy(est)
            aligned.align(ref, correct_scale=True)
            a, b = plane
            if reference is None:
                reference = ref.positions_xyz[:, [a, b]]
            positions = aligned.positions_xyz[:, [a, b]]
            ax.plot(positions[:, 0], positions[:, 1], color=f"C{index}", label=frontend)
        if reference is not None:
            ax.plot(reference[:, 0], reference[:, 1], "k--", linewidth=1.5, label="ground truth")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        ax.set_title(f"Sequence {sequence}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in axes.flat[len(sequences):]:
        ax.set_visible(False)
    fig.suptitle("Aligned trajectory overlays by sequence")
    fig.tight_layout()
    fig.savefig(Path(output) / "trajectory_overlays.png", dpi=150)
    plt.close(fig)


def _write_failure_thresholds(rows, output):
    columns = ("frontend", "degradation", "lowest_lost_level", "sequences_lost")
    groups = sorted({
        (row.get("frontend", ""), row.get("degradation", ""))
        for row in rows if row.get("degradation") not in (None, "", "none")
    })
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for frontend, degradation in groups:
            subset = [
                row for row in rows
                if row.get("frontend") == frontend
                and row.get("degradation") == degradation
                and row.get("status") == "complete"
            ]
            lost_levels = [
                _number(row, "level") for row in subset if _is_tracking_failure(row)
            ]
            lowest = min(lost_levels) if lost_levels else float("nan")
            sequences = sorted({
                row.get("sequence", "") for row in subset
                if _is_tracking_failure(row) and _number(row, "level") == lowest
            }) if math.isfinite(lowest) else []
            writer.writerow({
                "frontend": frontend,
                "degradation": degradation,
                "lowest_lost_level": lowest if math.isfinite(lowest) else "",
                "sequences_lost": ";".join(sequences),
            })


def _write_stress_summary(rows, output):
    columns = (
        "degradation", "level", "frontend", "n_runs", "n_sequences",
        "n_ate_runs", "n_rpe_trans_runs", "n_rpe_rot_runs",
        "ate_mean_m", "ate_sd_m", "rpe_trans_mean_m", "rpe_trans_sd_m",
        "rpe_rot_mean_deg", "rpe_rot_sd_deg", "runtime_mean_ms",
        "mean_failed_frames", "runs_with_loss_event", "runs_with_nan_ate",
        "runs_never_started",
    )
    stress_rows = [
        row for row in rows
        if row.get("status") == "complete"
        and row.get("degradation") not in (None, "", "none")
    ]
    groups = sorted({
        (row.get("degradation", ""), _number(row, "level"), row.get("frontend", ""))
        for row in stress_rows
    })
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for degradation, level, frontend in groups:
            subset = [
                row for row in stress_rows
                if row.get("degradation") == degradation
                and _number(row, "level") == level
                and row.get("frontend") == frontend
            ]
            ate_mean, ate_sd = _mean_spread(
                [_number(row, "ate_rmse_m") for row in subset]
            )
            trans_mean, trans_sd = _mean_spread(
                [_number(row, "rpe_trans_rmse_m") for row in subset]
            )
            rot_mean, rot_sd = _mean_spread(
                [_number(row, "rpe_rot_rmse_deg") for row in subset]
            )
            runtime_mean, _ = _mean_spread(
                [_number(row, "mean_ms_per_frame") for row in subset]
            )
            failed_frames, _ = _mean_spread(
                [_number(row, "n_failed_frames") for row in subset]
            )
            writer.writerow({
                "degradation": degradation,
                "level": level,
                "frontend": frontend,
                "n_runs": len(subset),
                "n_sequences": len({row.get("sequence") for row in subset}),
                "n_ate_runs": sum(
                    math.isfinite(_number(row, "ate_rmse_m")) for row in subset
                ),
                "n_rpe_trans_runs": sum(
                    math.isfinite(_number(row, "rpe_trans_rmse_m")) for row in subset
                ),
                "n_rpe_rot_runs": sum(
                    math.isfinite(_number(row, "rpe_rot_rmse_deg")) for row in subset
                ),
                "ate_mean_m": ate_mean,
                "ate_sd_m": ate_sd,
                "rpe_trans_mean_m": trans_mean,
                "rpe_trans_sd_m": trans_sd,
                "rpe_rot_mean_deg": rot_mean,
                "rpe_rot_sd_deg": rot_sd,
                "runtime_mean_ms": runtime_mean,
                "mean_failed_frames": failed_frames,
                "runs_with_loss_event": sum(_has_loss_event(row) for row in subset),
                "runs_with_nan_ate": sum(
                    not math.isfinite(_number(row, "ate_rmse_m")) for row in subset
                ),
                "runs_never_started": sum(
                    row.get("tracking_started") == "False" for row in subset
                ),
            })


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
    _write_failure_thresholds(rows, output / "failure_thresholds.csv")
    _write_stress_summary(rows, output / "stress_summary.csv")
    _plot_clean(rows, output)
    _plot_trajectories(rows, output)
    print(f"Analysis summary and figures written to {output.resolve()}")


if __name__ == "__main__":
    main()
