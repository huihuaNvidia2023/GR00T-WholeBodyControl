#!/usr/bin/env python3
"""Convert Agile .npz motion files to the CSV folder format expected by
the GR00T g1_deploy_onnx_ref C++ pipeline.

The NPZ stores joints in MuJoCo order and bodies for the full 30-link
URDF model.  The CSV output stores joints in IsaacLab order and only
the 14 tracked bodies used by the deployment pipeline.

Usage:
    python convert_npz_to_csv.py <input.npz> <output_dir>

Example:
    python convert_npz_to_csv.py \
        ../reference/agile_motion/dance_jumpinplace_poses_120_jpos_rename_50hz.npz \
        ../reference/agile_motion/dance_jumpinplace_poses_120_jpos_rename_50hz
"""

import argparse
import os
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Joint ordering: MuJoCo (NPZ source) → IsaacLab (CSV target)
# ---------------------------------------------------------------------------
# The NPZ stores 29 joints in MuJoCo order.  The C++ pipeline expects
# IsaacLab order.  This array maps IsaacLab index -> MuJoCo index, so that
# `joint_pos_mj[:, MUJOCO_TO_ISAACLAB]` produces IsaacLab-ordered output.
# Taken from the `mujoco_to_isaaclab` array in policy_parameters.hpp.
MUJOCO_TO_ISAACLAB = [
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
]

# ---------------------------------------------------------------------------
# Body ordering
# ---------------------------------------------------------------------------
# Full body list in the NPZ (URDF ordering, 30 bodies).
MOTION_BODY_NAMES = [
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
]

# The 14 tracked bodies that the C++ pipeline stores in CSVs.
TRACKED_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]


def _npz_body_indices() -> list[int]:
    """Return indices into the full 30-body NPZ arrays for the 14 tracked bodies."""
    return [MOTION_BODY_NAMES.index(name) for name in TRACKED_BODY_NAMES]


def _write_csv(path: str, header: str, data: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write(header + "\n")
        for row in data:
            f.write(",".join(f"{v:.6f}" for v in row) + "\n")


def convert(npz_path: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    data = np.load(npz_path)

    joint_pos_mj = data["joint_pos"].astype(np.float32)   # (T, 29)
    joint_vel_mj = data["joint_vel"].astype(np.float32)   # (T, 29)
    body_pos_w = data["body_pos_w"].astype(np.float32)     # (T, N_bodies, 3)
    body_quat_w = data["body_quat_w"].astype(np.float32)   # (T, N_bodies, 4)

    T = joint_pos_mj.shape[0]
    num_joints = joint_pos_mj.shape[1]
    assert num_joints == 29, f"Expected 29 joints, got {num_joints}"

    # Optional velocity arrays (may not exist in all NPZ files)
    has_body_lin_vel = "body_lin_vel_w" in data
    has_body_ang_vel = "body_ang_vel_w" in data
    if has_body_lin_vel:
        body_lin_vel_w = data["body_lin_vel_w"].astype(np.float32)
    if has_body_ang_vel:
        body_ang_vel_w = data["body_ang_vel_w"].astype(np.float32)

    # --- Joint remapping: MuJoCo → IsaacLab ---
    joint_pos_isa = joint_pos_mj[:, MUJOCO_TO_ISAACLAB]
    joint_vel_isa = joint_vel_mj[:, MUJOCO_TO_ISAACLAB]

    # --- Body subsetting: all 30 → 14 tracked ---
    body_idx = _npz_body_indices()
    body_pos_tracked = body_pos_w[:, body_idx]      # (T, 14, 3)
    body_quat_tracked = body_quat_w[:, body_idx]    # (T, 14, 4)

    num_bodies = len(body_idx)

    # --- Write joint CSVs ---
    joint_header = ",".join(f"joint_{i}" for i in range(num_joints))
    _write_csv(os.path.join(out_dir, "joint_pos.csv"), joint_header, joint_pos_isa)
    _write_csv(os.path.join(out_dir, "joint_vel.csv"), joint_header, joint_vel_isa)

    # --- Write body_pos CSV (flattened: body_0_x,body_0_y,body_0_z,...) ---
    pos_header = ",".join(
        f"body_{i}_{c}" for i in range(num_bodies) for c in ("x", "y", "z")
    )
    body_pos_flat = body_pos_tracked.reshape(T, -1)
    _write_csv(os.path.join(out_dir, "body_pos.csv"), pos_header, body_pos_flat)

    # --- Write body_quat CSV (flattened: body_0_w,body_0_x,body_0_y,body_0_z,...) ---
    quat_header = ",".join(
        f"body_{i}_{c}" for i in range(num_bodies) for c in ("w", "x", "y", "z")
    )
    body_quat_flat = body_quat_tracked.reshape(T, -1)
    _write_csv(os.path.join(out_dir, "body_quat.csv"), quat_header, body_quat_flat)

    # --- Write body velocity CSVs (if present) ---
    if has_body_lin_vel:
        lin_vel_tracked = body_lin_vel_w[:, body_idx]
        vel_header = ",".join(
            f"body_{i}_{c}" for i in range(num_bodies) for c in ("vel_x", "vel_y", "vel_z")
        )
        _write_csv(
            os.path.join(out_dir, "body_lin_vel.csv"),
            vel_header,
            lin_vel_tracked.reshape(T, -1),
        )

    if has_body_ang_vel:
        ang_vel_tracked = body_ang_vel_w[:, body_idx]
        angvel_header = ",".join(
            f"body_{i}_{c}" for i in range(num_bodies) for c in ("angvel_x", "angvel_y", "angvel_z")
        )
        _write_csv(
            os.path.join(out_dir, "body_ang_vel.csv"),
            angvel_header,
            ang_vel_tracked.reshape(T, -1),
        )

    # --- Write metadata.txt ---
    meta_path = os.path.join(out_dir, "metadata.txt")
    motion_name = Path(npz_path).stem
    with open(meta_path, "w") as f:
        f.write(f"Metadata for: {motion_name}\n")
        f.write("=" * 30 + "\n\n")
        f.write("Body part indexes:\n")
        f.write(str(np.array(body_idx)) + "\n\n")
        f.write(f"Total timesteps: {T}\n\n")
        f.write("Data arrays summary:\n")
        f.write(f"  joint_pos: ({T}, {num_joints}) (float32)\n")
        f.write(f"  joint_vel: ({T}, {num_joints}) (float32)\n")
        f.write(f"  body_pos_w: ({T}, {num_bodies}, 3) (float32)\n")
        f.write(f"  body_quat_w: ({T}, {num_bodies}, 4) (float32)\n")
        if has_body_lin_vel:
            f.write(f"  body_lin_vel_w: ({T}, {num_bodies}, 3) (float32)\n")
        if has_body_ang_vel:
            f.write(f"  body_ang_vel_w: ({T}, {num_bodies}, 3) (float32)\n")
        f.write(f"  _body_indexes: ({num_bodies},) (int64)\n")
        f.write(f"  time_step_total: () (int64)\n")

    print(f"Converted {npz_path} → {out_dir}")
    print(f"  Timesteps: {T}")
    print(f"  Joints: {num_joints} (remapped MuJoCo → IsaacLab)")
    print(f"  Bodies: {num_bodies} (subset of {body_pos_w.shape[1]})")
    print(f"  Torso body index in CSV: {TRACKED_BODY_NAMES.index('torso_link')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Agile .npz motion to CSV folder")
    parser.add_argument("input_npz", help="Path to the .npz motion file")
    parser.add_argument("output_dir", help="Output directory for CSV files")
    args = parser.parse_args()
    convert(args.input_npz, args.output_dir)
