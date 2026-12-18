"""ATE / RPE with the evo library after Sim(3) (or SE(3)) alignment."""
import copy
import os

import numpy as np
from evo.core import metrics
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface


def evaluate(est_poses, gt_poses, timestamps, out_dir, sim3=True, rpe_delta_m=100.0,
             plane=(0, 2), tracking_started=True):
    os.makedirs(out_dir, exist_ok=True)
    ts = np.asarray(timestamps, dtype=float)
    ref = PoseTrajectory3D(poses_se3=list(gt_poses), timestamps=ts)
    est = PoseTrajectory3D(poses_se3=list(est_poses), timestamps=ts)
    file_interface.write_tum_trajectory_file(os.path.join(out_dir, "gt.tum"), ref)
    file_interface.write_tum_trajectory_file(os.path.join(out_dir, "est.tum"), est)

    aligned = copy.deepcopy(est)
    out = {}
    if not tracking_started:
        out["align_scale"] = out["ate_rmse_m"] = float("nan")
        out["ate_note"] = "tracker never produced a valid pose; treat as tracking failure"
    else:
        try:
            _, _, s = aligned.align(ref, correct_scale=sim3)
            out["align_scale"] = float(s)
            ape = metrics.APE(metrics.PoseRelation.translation_part)
            ape.process_data((ref, aligned))
            out["ate_rmse_m"] = float(ape.get_statistic(metrics.StatisticsType.rmse))
        except Exception as e:  # e.g. a degenerate trajectory cannot be aligned
            out["align_scale"] = out["ate_rmse_m"] = float("nan")
            out["ate_note"] = f"alignment failed ({type(e).__name__}): trajectory degenerate, treat as tracking failure"

    if not tracking_started:
        out["rpe_trans_rmse_m"] = out["rpe_rot_rmse_deg"] = float("nan")
        out["rpe_note"] = "tracker never produced a valid pose; treat as tracking failure"
    else:
        for name, rel in (("rpe_trans_rmse_m", metrics.PoseRelation.translation_part),
                          ("rpe_rot_rmse_deg", metrics.PoseRelation.rotation_angle_deg)):
            try:
                rpe = metrics.RPE(rel, rpe_delta_m, metrics.Unit.meters, 0.1, True)
                rpe.process_data((ref, est))          # RPE is alignment-free
                out[name] = float(rpe.get_statistic(metrics.StatisticsType.rmse))
            except Exception as e:                    # e.g. trajectory shorter than delta
                out[name] = float("nan")
                out["rpe_note"] = f"RPE at {rpe_delta_m} m failed: {type(e).__name__}"
    out["path_length_m"] = float(ref.path_length)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a, b = plane
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(ref.positions_xyz[:, a], ref.positions_xyz[:, b], "k-", label="ground truth")
        if tracking_started:
            ax.plot(aligned.positions_xyz[:, a], aligned.positions_xyz[:, b], "C0-", label="estimate")
        else:
            ax.text(0.5, 0.5, "no valid pose estimates", transform=ax.transAxes,
                    ha="center", va="center")
        ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=.3)
        fig.savefig(os.path.join(out_dir, "trajectory.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        pass
    return out
