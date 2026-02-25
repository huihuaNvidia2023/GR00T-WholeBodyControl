"""Motion tracker that loads .npz motion data and provides motion-tracking
commands and anchor body poses, with heading compensation for real deployment.

Adapted from Agile's sim2mujoco MotionTracker.
"""

from pathlib import Path
from typing import Optional

import numpy as np

from decoupled_wbc.control.policy.agile.quat_utils import (
    euler_z_to_quat,
    extract_yaw_quat,
    extract_yaw_quat_inv,
    quat_conjugate,
    quat_mul,
    quat_to_rotation_matrix,
)


class MotionTracker:
    """Loads an .npz motion file and provides per-step motion commands
    with heading compensation for real-world deployment.

    The motion file is expected to contain (T = number of timesteps):
        joint_pos:   (T, N_motion_joints)
        joint_vel:   (T, N_motion_joints)
        body_pos_w:  (T, N_bodies, 3)
        body_quat_w: (T, N_bodies, 4)  -- (w, x, y, z)
    """

    def __init__(
        self,
        motion_file: str,
        motion_joint_names: list[str],
        policy_joint_names: list[str],
        anchor_body_name: str,
        motion_body_names: list[str],
    ):
        data = np.load(motion_file)
        raw_joint_pos = data["joint_pos"].astype(np.float32)
        raw_joint_vel = data["joint_vel"].astype(np.float32)
        self.body_pos_w = data["body_pos_w"].astype(np.float32)
        self.body_quat_w = data["body_quat_w"].astype(np.float32)

        self.num_frames = raw_joint_pos.shape[0]
        self.time_step = 0

        # Build joint reorder mapping: motion file order -> policy order
        motion_to_policy = []
        for pname in policy_joint_names:
            idx = motion_joint_names.index(pname)
            motion_to_policy.append(idx)
        motion_to_policy = np.array(motion_to_policy)

        self.joint_pos = raw_joint_pos[:, motion_to_policy]
        self.joint_vel = raw_joint_vel[:, motion_to_policy]

        # Find anchor body index in the motion body list
        self.anchor_idx = motion_body_names.index(anchor_body_name)

        # Heading compensation state (initialized on first use)
        self._heading_transform: Optional[np.ndarray] = None
        self._delta_heading: float = 0.0
        self._needs_reinit: bool = True
        self._init_ref_root_quat: Optional[np.ndarray] = None

        print(
            f"MotionTracker: loaded {self.num_frames} frames, "
            f"{self.joint_pos.shape[1]} joints from {Path(motion_file).name}"
        )

    def get_command(self) -> np.ndarray:
        """Return the generated command for the current timestep:
        concatenation of [joint_pos, joint_vel] in policy joint order."""
        return np.concatenate([
            self.joint_pos[self.time_step],
            self.joint_vel[self.time_step],
        ])

    def get_anchor_quat_w(self) -> np.ndarray:
        """Return the anchor body quaternion (w,x,y,z) in world frame at current timestep."""
        return self.body_quat_w[self.time_step, self.anchor_idx].copy()

    def get_anchor_pos_w(self) -> np.ndarray:
        """Return the anchor body position in world frame at current timestep."""
        return self.body_pos_w[self.time_step, self.anchor_idx].copy()

    def step(self):
        """Advance to the next frame (wraps around)."""
        self.time_step = (self.time_step + 1) % self.num_frames

    def reinitialize_heading(self):
        """Request heading reinitialization on the next call to compute_anchor_ori_b."""
        self._needs_reinit = True

    def set_delta_heading(self, delta: float):
        """Set user-controlled yaw offset in radians."""
        self._delta_heading = delta

    def adjust_delta_heading(self, increment: float):
        """Incrementally adjust the user-controlled yaw offset."""
        self._delta_heading += increment

    def compute_anchor_ori_b(self, current_base_quat: np.ndarray) -> np.ndarray:
        """Compute relative anchor orientation with heading compensation.

        Returns a 6-dim vector: first two columns of the relative rotation
        matrix, flattened.

        Matches the C++ GatherMotionAnchorOrientationMutiFrame algorithm.
        """
        if self._needs_reinit:
            init_heading = extract_yaw_quat(current_base_quat)
            self._init_ref_root_quat = self.body_quat_w[self.time_step, 0].copy()
            data_heading_inv = extract_yaw_quat_inv(self._init_ref_root_quat)
            self._heading_transform = quat_mul(init_heading, data_heading_inv)
            self._needs_reinit = False

        heading_transform = self._heading_transform.copy()
        if self._delta_heading != 0.0:
            delta_quat = euler_z_to_quat(self._delta_heading)
            heading_transform = quat_mul(delta_quat, heading_transform)

        ref_root_quat = self.get_anchor_quat_w()
        aligned_ref_quat = quat_mul(heading_transform, ref_root_quat)

        relative_quat = quat_mul(quat_conjugate(current_base_quat), aligned_ref_quat)
        rot = quat_to_rotation_matrix(relative_quat)
        return rot[:, :2].flatten().astype(np.float32)

    def compute_anchor_pos_b(
        self, current_base_quat: np.ndarray, current_base_pos: np.ndarray
    ) -> np.ndarray:
        """Compute relative anchor position in body frame (privileged, sim-only).

        Returns a 3-dim vector.
        """
        from decoupled_wbc.control.policy.agile.quat_utils import quat_rotate_inverse

        target_pos = self.get_anchor_pos_w()
        diff = target_pos - current_base_pos
        return quat_rotate_inverse(current_base_quat, diff).astype(np.float32)

    @classmethod
    def from_yaml_config(cls, yaml_config: dict, policy_joint_names: list[str]) -> "MotionTracker":
        """Create a MotionTracker from the YAML IO descriptor's motion_tracking section."""
        mt_cfg = yaml_config["motion_tracking"]

        motion_file = mt_cfg["motion_file"]
        if not Path(motion_file).is_absolute():
            motion_file = str(Path(yaml_config.get("_yaml_dir", "")) / motion_file)

        return cls(
            motion_file=motion_file,
            motion_joint_names=mt_cfg["motion_joint_names"],
            policy_joint_names=policy_joint_names,
            anchor_body_name=mt_cfg["anchor_body_name"],
            motion_body_names=mt_cfg["motion_body_names"],
        )
