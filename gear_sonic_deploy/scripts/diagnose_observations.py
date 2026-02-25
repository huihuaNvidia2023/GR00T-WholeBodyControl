#!/usr/bin/env python3
"""Diagnostic: compare observation computation between training and deployment.

Loads the original NPZ and the converted CSV, picks a frame, simulates
a standing robot pose, and computes all 7 observation terms both ways:
  1) "Training" path: replicate what IsaacLab MotionCommand + tracking_observations produce
  2) "Deployment" path: replicate what the C++ g1_deploy_onnx_ref produces from the CSV

Prints a side-by-side diff to reveal any mismatch.

Usage:
    python diagnose_observations.py
"""

import math
import numpy as np

# ===== Constants from policy_parameters.hpp =====

MUJOCO_TO_ISAACLAB = [
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
]
ISAACLAB_TO_MUJOCO = [
    0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
    11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28,
]

DEFAULT_ANGLES_MJ = np.array([
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,       # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,       # right leg
    0.0, 0.0, 0.0,                                 # waist
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,           # left arm
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,          # right arm
], dtype=np.float64)

MOTION_JOINT_NAMES_MJ = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

TRACKED_BODY_NAMES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]

MOTION_BODY_NAMES_URDF = [
    "pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
    "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
    "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
    "waist_yaw_link", "waist_roll_link", "torso_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
    "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
    "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
]

TORSO_IDX_IN_TRACKED = TRACKED_BODY_NAMES.index("torso_link")  # 7
TORSO_IDX_IN_URDF = MOTION_BODY_NAMES_URDF.index("torso_link")  # 15

# ===== Quaternion utilities (matching math_utils.hpp, wxyz convention) =====

def quat_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return np.array([w, x, y, z])

def quat_rotate(q, v):
    q_w = q[0]
    q_vec = q[1:4]
    scale_a = 2.0 * q_w * q_w - 1.0
    a = v * scale_a
    cross_qv = np.cross(q_vec, v)
    b = cross_qv * q_w * 2.0
    dot_qv = np.dot(q_vec, v)
    c = q_vec * dot_qv * 2.0
    return a + b + c

def calc_heading_quat(q):
    ref_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rot_dir = quat_rotate(q, ref_dir)
    heading = math.atan2(rot_dir[1], rot_dir[0])
    return quat_from_angle_axis(heading, np.array([0.0, 0.0, 1.0]))

def calc_heading_quat_inv(q):
    ref_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    rot_dir = quat_rotate(q, ref_dir)
    heading = math.atan2(rot_dir[1], rot_dir[0])
    return quat_from_angle_axis(-heading, np.array([0.0, 0.0, 1.0]))

def quat_from_angle_axis(angle, axis):
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    theta = angle / 2.0
    q = np.array([math.cos(theta), *(axis * math.sin(theta))])
    return q / (np.linalg.norm(q) + 1e-12)

def quat_to_rotation_matrix(q):
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])
    return R

# ===== Load data =====

NPZ_PATH = "reference/agile_motion/dance_jumpinplace_poses_120_jpos_rename_50hz.npz"
CSV_DIR = "reference/agile_motion/dance_jumpinplace_poses_120_jpos_rename_50hz"

TEST_FRAME = 0

print("=" * 80)
print("OBSERVATION DIAGNOSTIC")
print("=" * 80)

# Load NPZ (original MuJoCo-order data)
npz = np.load(NPZ_PATH)
npz_joint_pos_mj = npz["joint_pos"]       # (T, 29) MuJoCo order
npz_joint_vel_mj = npz["joint_vel"]       # (T, 29) MuJoCo order
npz_body_quat_w = npz["body_quat_w"]      # (T, 30, 4) all URDF bodies, wxyz

# Load CSV (should be IsaacLab-order after our conversion)
import csv
def read_csv(path):
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        return np.array([[float(x) for x in row] for row in reader])

csv_joint_pos = read_csv(f"{CSV_DIR}/joint_pos.csv")   # (T, 29) should be IsaacLab order
csv_joint_vel = read_csv(f"{CSV_DIR}/joint_vel.csv")   # (T, 29)
csv_body_quat = read_csv(f"{CSV_DIR}/body_quat.csv")   # (T, 14*4) flattened

T = npz_joint_pos_mj.shape[0]
print(f"NPZ frames: {T}, CSV frames: {csv_joint_pos.shape[0]}")
print(f"Test frame: {TEST_FRAME}")

# ===== Simulate a robot state (standing at default pose) =====
# Use the motion's first frame as both the robot state and reference
# (simulating perfect tracking, like training after reset)
robot_joint_pos_isa = npz_joint_pos_mj[TEST_FRAME][MUJOCO_TO_ISAACLAB]
robot_joint_vel_isa = npz_joint_vel_mj[TEST_FRAME][MUJOCO_TO_ISAACLAB]
default_angles_isa = DEFAULT_ANGLES_MJ[MUJOCO_TO_ISAACLAB]

# Torso quat from NPZ (this is what the robot IMU would read if perfectly tracking)
robot_torso_quat = npz_body_quat_w[TEST_FRAME, TORSO_IDX_IN_URDF]  # wxyz

print(f"\nRobot torso quat (wxyz): {robot_torso_quat}")
_rd = quat_rotate(robot_torso_quat.astype(np.float64), np.array([1.0, 0.0, 0.0]))
print(f"Robot torso heading: {math.degrees(math.atan2(_rd[1], _rd[0])):.2f} deg")

# ===================================================================
# PATH 1: Training observation computation
# ===================================================================
print("\n" + "=" * 80)
print("PATH 1: TRAINING (IsaacLab MotionCommand + tracking_observations)")
print("=" * 80)

# In training, MotionCommand remaps NPZ from MuJoCo to IsaacLab at load time
train_cmd_joint_pos = npz_joint_pos_mj[TEST_FRAME][MUJOCO_TO_ISAACLAB]
train_cmd_joint_vel = npz_joint_vel_mj[TEST_FRAME][MUJOCO_TO_ISAACLAB]

# command observation = [joint_pos, joint_vel] in IsaacLab order
train_obs_command = np.concatenate([train_cmd_joint_pos, train_cmd_joint_vel])

# motion_anchor_ori_b: subtract_frame_transforms(robot_torso, ref_torso)
# In training after reset, robot ≈ reference, so we use the same torso quat
ref_torso_quat = npz_body_quat_w[TEST_FRAME, TORSO_IDX_IN_URDF]
train_rel_quat = quat_mul(quat_conjugate(robot_torso_quat), ref_torso_quat)
train_rot_mat = quat_to_rotation_matrix(train_rel_quat)
train_obs_anchor_ori = train_rot_mat[:, :2].flatten()  # first 2 cols, row-wise

# base_ang_vel (zero for static)
train_obs_base_ang_vel = np.zeros(3)

# joint_pos_rel = current - default (both in IsaacLab order)
train_obs_joint_pos = robot_joint_pos_isa - default_angles_isa

# joint_vel_rel = current vel (IsaacLab order)
train_obs_joint_vel = robot_joint_vel_isa

# last_action (zero for first step)
train_obs_last_action = np.zeros(29)

print(f"command (first 5):       {train_obs_command[:5]}")
print(f"anchor_ori_b:            {train_obs_anchor_ori}")
print(f"base_ang_vel:            {train_obs_base_ang_vel}")
print(f"joint_pos_rel (first 5): {train_obs_joint_pos[:5]}")
print(f"joint_vel_rel (first 5): {train_obs_joint_vel[:5]}")
print(f"last_action (first 5):   {train_obs_last_action[:5]}")

# ===================================================================
# PATH 2: C++ deployment observation computation
# ===================================================================
print("\n" + "=" * 80)
print("PATH 2: DEPLOYMENT (C++ g1_deploy_onnx_ref from CSV)")
print("=" * 80)

# motion_joint_positions: read directly from CSV
deploy_obs_motion_joint_pos = csv_joint_pos[TEST_FRAME]

# motion_joint_velocities: read directly from CSV
deploy_obs_motion_joint_vel = csv_joint_vel[TEST_FRAME]

# motion_torso_anchor_orientation: heading compensation + relative rotation
# At init (frame 0): heading_transform = yaw(robot_torso) * inv_yaw(ref_torso)
init_heading = calc_heading_quat(robot_torso_quat)
# Reference torso from CSV body index 7
csv_ref_torso_quat = csv_body_quat[TEST_FRAME].reshape(14, 4)[TORSO_IDX_IN_TRACKED]
init_ref_heading_inv = calc_heading_quat_inv(csv_ref_torso_quat)
heading_transform = quat_mul(init_heading, init_ref_heading_inv)

# Apply heading to reference
aligned_ref = quat_mul(heading_transform, csv_ref_torso_quat)
deploy_rel_quat = quat_mul(quat_conjugate(robot_torso_quat), aligned_ref)
deploy_rot_mat = quat_to_rotation_matrix(deploy_rel_quat)
deploy_obs_anchor_ori = deploy_rot_mat[:, :2].flatten()

# base_angular_velocity (zero for static)
deploy_obs_base_ang_vel = np.zeros(3)

# body_joint_positions: body_q[i] = hardware[B[i]] - default[B[i]]
# In IsaacLab order: body_q[isa] = robot_joint[mj] - default[mj]
# which equals robot_joint_isa - default_isa
deploy_obs_joint_pos = robot_joint_pos_isa - default_angles_isa

# body_joint_velocities
deploy_obs_joint_vel = robot_joint_vel_isa

# last_actions (zero for first step)
deploy_obs_last_action = np.zeros(29)

print(f"motion_joint_pos (first 5): {deploy_obs_motion_joint_pos[:5]}")
print(f"anchor_ori_b:               {deploy_obs_anchor_ori}")
print(f"base_ang_vel:               {deploy_obs_base_ang_vel}")
print(f"joint_pos_rel (first 5):    {deploy_obs_joint_pos[:5]}")
print(f"joint_vel_rel (first 5):    {deploy_obs_joint_vel[:5]}")
print(f"last_action (first 5):      {deploy_obs_last_action[:5]}")

# ===================================================================
# COMPARISON
# ===================================================================
print("\n" + "=" * 80)
print("COMPARISON: Training vs Deployment")
print("=" * 80)

def compare(name, train, deploy, tol=1e-5):
    diff = np.abs(train - deploy)
    max_diff = np.max(diff)
    if max_diff > tol:
        idx = np.argmax(diff)
        print(f"  MISMATCH {name}: max_diff={max_diff:.8f} at index {idx}")
        print(f"    Training[{idx}] = {train[idx]:.8f}")
        print(f"    Deploy[{idx}]   = {deploy[idx]:.8f}")
        if len(train) <= 30:
            mismatches = np.where(diff > tol)[0]
            for i in mismatches:
                print(f"    [{i:2d}] train={train[i]:12.8f}  deploy={deploy[i]:12.8f}  diff={diff[i]:.8f}")
    else:
        print(f"  OK       {name}: max_diff={max_diff:.2e}")

# Obs 1+2: command = [joint_pos, joint_vel] vs motion_joint_pos + motion_joint_vel
deploy_command = np.concatenate([deploy_obs_motion_joint_pos, deploy_obs_motion_joint_vel])
compare("command (motion_joint_pos + motion_joint_vel)", train_obs_command, deploy_command)

# Obs 3: anchor orientation
compare("motion_anchor_ori_b", train_obs_anchor_ori, deploy_obs_anchor_ori)

# Obs 4: base angular velocity
compare("base_angular_velocity", train_obs_base_ang_vel, deploy_obs_base_ang_vel)

# Obs 5: joint positions
compare("body_joint_positions", train_obs_joint_pos, deploy_obs_joint_pos)

# Obs 6: joint velocities
compare("body_joint_velocities", train_obs_joint_vel, deploy_obs_joint_vel)

# Obs 7: last actions
compare("last_actions", train_obs_last_action, deploy_obs_last_action)

# ===================================================================
# Detailed joint-by-joint comparison for command observation
# ===================================================================
print("\n" + "=" * 80)
print("DETAILED: Joint positions in command observation (IsaacLab order)")
print("=" * 80)
print(f"{'ISA idx':>7} {'MJ idx':>7} {'Joint name':<30} {'Train':>12} {'Deploy':>12} {'Diff':>12}")
print("-" * 85)
for isa in range(29):
    mj = MUJOCO_TO_ISAACLAB[isa]
    name = MOTION_JOINT_NAMES_MJ[mj]
    t_val = train_obs_command[isa]
    d_val = deploy_command[isa]
    diff = abs(t_val - d_val)
    flag = " ***" if diff > 1e-5 else ""
    print(f"{isa:7d} {mj:7d} {name:<30} {t_val:12.6f} {d_val:12.6f} {diff:12.8f}{flag}")

# ===================================================================
# Check CSV body_quat torso vs NPZ torso
# ===================================================================
print("\n" + "=" * 80)
print("DETAILED: Torso quaternion comparison")
print("=" * 80)
npz_torso_quat = npz_body_quat_w[TEST_FRAME, TORSO_IDX_IN_URDF]
csv_torso_quat = csv_body_quat[TEST_FRAME].reshape(14, 4)[TORSO_IDX_IN_TRACKED]
print(f"NPZ torso quat (URDF idx {TORSO_IDX_IN_URDF}): {npz_torso_quat}")
print(f"CSV torso quat (CSV  idx {TORSO_IDX_IN_TRACKED}): {csv_torso_quat}")
print(f"Diff: {np.abs(npz_torso_quat - csv_torso_quat)}")

# Also check pelvis (body 0)
npz_pelvis_quat = npz_body_quat_w[TEST_FRAME, 0]
csv_pelvis_quat = csv_body_quat[TEST_FRAME].reshape(14, 4)[0]
print(f"\nNPZ pelvis quat (URDF idx 0): {npz_pelvis_quat}")
print(f"CSV pelvis quat (CSV  idx 0): {csv_pelvis_quat}")
print(f"Diff: {np.abs(npz_pelvis_quat - csv_pelvis_quat)}")

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
