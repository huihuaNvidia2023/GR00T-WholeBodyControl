"""Generic Agile policy adapter for GR00T-WholeBodyControl.

Loads any Agile-exported ONNX policy via its IO descriptor YAML.
Supports both motion-tracking (whole-body) and locomotion (lower-body) tasks.
"""

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import onnxruntime as ort
import yaml

from decoupled_wbc.control.base.policy import Policy
from decoupled_wbc.control.policy.agile.motion_tracker import MotionTracker
from decoupled_wbc.control.policy.agile.quat_utils import (
    quat_rotate_inverse,
)
from decoupled_wbc.control.policy.agile.velocity_command_source import (
    VelocityCommandSource,
)
from decoupled_wbc.control.utils.gear_wbc_utils import get_gravity_orientation


class G1AgilePolicy(Policy):
    """Generic policy that runs any Agile-trained ONNX model.

    Observation assembly is fully driven by the IO descriptor YAML --
    the same code handles motion tracking, locomotion, and future tasks.
    """

    def __init__(
        self,
        robot_model,
        io_yaml_path: str,
        onnx_path: str,
        motion_npz_path: Optional[str] = None,
    ):
        self.robot_model = robot_model
        self.io_config = self._load_io_yaml(io_yaml_path)

        # ── Joint order mapping ──────────────────────────────────────
        policy_joint_names: list[str] = self.io_config["articulations"]["robot"]["joint_names"]
        wbc_joint_names = self._get_wbc_body_joint_names()

        # obs_reorder[i] = index in wbc extracted array for policy joint i
        # Usage: policy_ordered = wbc_extracted[obs_reorder]
        self.obs_reorder = self._build_reorder_index(wbc_joint_names, policy_joint_names)

        # ── Action configuration ─────────────────────────────────────
        action_cfg = self.io_config["actions"][0]
        self.action_joint_names: list[str] = action_cfg["joint_names"]
        self.num_actions = action_cfg["shape"][0]
        self.action_scale = np.array(action_cfg["scale"][0], dtype=np.float32)
        self.action_offset = np.array(action_cfg["offset"], dtype=np.float32)

        # act_to_wbc_pos[i] = position in wbc body array for action joint i
        # Usage: wbc_body_array[act_to_wbc_pos[i]] = action_value[i]
        self.act_to_wbc_pos = self._build_reorder_index(
            wbc_joint_names, self.action_joint_names
        )

        all_body_joints = set(wbc_joint_names)
        action_joints = set(self.action_joint_names)
        self.is_whole_body = action_joints == all_body_joints

        # ── Default joint positions (in policy order) ────────────────
        self.default_joint_pos = np.array(
            self.io_config["articulations"]["robot"]["default_joint_pos"], dtype=np.float32
        )

        # ── PD gains from YAML ───────────────────────────────────────
        robot_cfg = self.io_config["articulations"]["robot"]
        self.stiffness = np.array(robot_cfg.get("default_joint_stiffness", []), dtype=np.float32)
        self.damping = np.array(robot_cfg.get("default_joint_damping", []), dtype=np.float32)

        # ── Command source (auto-select) ─────────────────────────────
        self.motion_tracker: Optional[MotionTracker] = None
        self.velocity_cmd: Optional[VelocityCommandSource] = None

        has_motion_tracking = "motion_tracking" in self.io_config and motion_npz_path is not None
        if has_motion_tracking:
            mt_cfg = self.io_config["motion_tracking"]
            self.motion_tracker = MotionTracker(
                motion_file=motion_npz_path,
                motion_joint_names=mt_cfg["motion_joint_names"],
                policy_joint_names=policy_joint_names,
                anchor_body_name=mt_cfg["anchor_body_name"],
                motion_body_names=mt_cfg["motion_body_names"],
            )
        else:
            cmd_dim = self._find_command_dim()
            self.velocity_cmd = VelocityCommandSource(cmd_dim)

        # ── Build observation dispatch table ─────────────────────────
        self._obs_dispatch: list[tuple[str, int, Callable]] = []
        self._total_obs_dim = 0
        for term in self.io_config["observations"]["policy"]:
            name = term["name"]
            dim = term["shape"][0]
            fn = self._get_obs_compute_fn(name)
            self._obs_dispatch.append((name, dim, fn))
            self._total_obs_dim += dim

        # ── Load ONNX model ──────────────────────────────────────────
        print(f"G1AgilePolicy: loading ONNX model from {onnx_path}")
        self._ort_session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        self._ort_output_name = self._ort_session.get_outputs()[0].name

        # ── State ────────────────────────────────────────────────────
        self.observation: Optional[dict] = None
        self.last_action_raw = np.zeros(self.num_actions, dtype=np.float32)
        self.use_policy_action = False
        self.use_teleop_policy_cmd = False
        self._was_active = False
        self._active_step_count = 0

        self._wbc_body_indices = self.robot_model.get_joint_group_indices("body")

        # ── Debug: print joint mappings for verification ─────────────
        print(f"\nG1AgilePolicy: obs_dim={self._total_obs_dim}, "
              f"action_dim={self.num_actions}, "
              f"whole_body={self.is_whole_body}, "
              f"command_source={'motion' if self.motion_tracker else 'velocity'}")
        print(f"  WBC body indices (Pinocchio DOF): {list(self._wbc_body_indices)}")
        print(f"  WBC body joint names: {wbc_joint_names}")
        print(f"  Policy joint names:   {policy_joint_names}")
        print(f"  obs_reorder:          {list(self.obs_reorder)}")
        print(f"  act_to_wbc_pos:       {list(self.act_to_wbc_pos)}")
        print(f"  Observation terms: {[(n, d) for n, d, _ in self._obs_dispatch]}")

    # ─── YAML loading ────────────────────────────────────────────────

    @staticmethod
    def _load_io_yaml(path: str) -> dict:
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        cfg["_yaml_dir"] = str(Path(path).parent)
        return cfg

    # ─── Joint order helpers ─────────────────────────────────────────

    def _get_wbc_body_joint_names(self) -> list[str]:
        """Return WBC body joint names, ordered by their Pinocchio DOF index
        (same order as observation['q'][body_indices])."""
        indices = self.robot_model.get_joint_group_indices("body")
        # Build reverse map: Pinocchio DOF index -> joint name
        dof_to_name = {
            idx: name for name, idx in self.robot_model.joint_to_dof_index.items()
        }
        return [dof_to_name[i] for i in indices]

    @staticmethod
    def _build_reorder_index(src_names: list[str], dst_names: list[str]) -> np.ndarray:
        """Build index array such that dst_array = src_array[index].

        For each name in dst_names, find its index in src_names.
        Only maps joints that appear in both lists.
        """
        dst_to_src = []
        for name in dst_names:
            if name in src_names:
                dst_to_src.append(src_names.index(name))
            else:
                dst_to_src.append(-1)
        return np.array(dst_to_src, dtype=np.int64)

    def _find_command_dim(self) -> int:
        """Find the dimension of the generated_commands observation term."""
        for term in self.io_config["observations"]["policy"]:
            if "command" in term["name"].lower():
                return term["shape"][0]
        return 5

    # ─── Observation dispatch ────────────────────────────────────────

    def _get_obs_compute_fn(self, name: str) -> Callable:
        dispatch = {
            "generated_commands": self._obs_generated_commands,
            "velocity_height_commands": self._obs_generated_commands,
            "motion_anchor_ori_b": self._obs_motion_anchor_ori_b,
            "motion_anchor_pos_b": self._obs_motion_anchor_pos_b,
            "projected_gravity": self._obs_projected_gravity,
            "base_lin_vel": self._obs_base_lin_vel,
            "base_ang_vel": self._obs_base_ang_vel,
            "joint_pos_rel": self._obs_joint_pos_rel,
            "joint_pos": self._obs_joint_pos_rel,
            "joint_vel_rel": self._obs_joint_vel_rel,
            "joint_vel": self._obs_joint_vel_rel,
            "last_action": self._obs_last_action,
            "actions": self._obs_last_action,
        }
        if name in dispatch:
            return dispatch[name]
        raise ValueError(
            f"G1AgilePolicy: unknown observation term '{name}'. "
            f"Supported: {list(dispatch.keys())}. "
            f"Add a handler in _get_obs_compute_fn() to support it."
        )

    def _obs_generated_commands(self) -> np.ndarray:
        if self.motion_tracker is not None:
            return self.motion_tracker.get_command()
        return self.velocity_cmd.get_command()

    def _obs_motion_anchor_ori_b(self) -> np.ndarray:
        if self.motion_tracker is None:
            return np.zeros(6, dtype=np.float32)
        base_quat = self.observation["floating_base_pose"][3:7].copy()
        return self.motion_tracker.compute_anchor_ori_b(base_quat)

    def _obs_motion_anchor_pos_b(self) -> np.ndarray:
        if self.motion_tracker is None:
            return np.zeros(3, dtype=np.float32)
        base_quat = self.observation["floating_base_pose"][3:7].copy()
        base_pos = self.observation["floating_base_pose"][0:3].copy()
        return self.motion_tracker.compute_anchor_pos_b(base_quat, base_pos)

    def _obs_projected_gravity(self) -> np.ndarray:
        quat = self.observation["floating_base_pose"][3:7].copy()
        return get_gravity_orientation(quat).astype(np.float32)

    def _obs_base_lin_vel(self) -> np.ndarray:
        # odostate provides world-frame velocity; Agile expects body-frame
        quat = self.observation["floating_base_pose"][3:7].copy()
        lin_vel_w = self.observation["floating_base_vel"][0:3].copy()
        return quat_rotate_inverse(quat, lin_vel_w).astype(np.float32)

    def _obs_base_ang_vel(self) -> np.ndarray:
        return self.observation["floating_base_vel"][3:6].copy().astype(np.float32)

    def _obs_joint_pos_rel(self) -> np.ndarray:
        qj = self.observation["q"][self._wbc_body_indices].copy()
        qj_policy = qj[self.obs_reorder]
        # Find the right offset from the YAML for this observation term
        for term in self.io_config["observations"]["policy"]:
            if term["name"] in ("joint_pos_rel", "joint_pos"):
                offsets = term.get("joint_pos_offsets")
                if offsets is not None:
                    return (qj_policy - np.array(offsets, dtype=np.float32)).astype(np.float32)
                break
        return (qj_policy - self.default_joint_pos).astype(np.float32)

    def _obs_joint_vel_rel(self) -> np.ndarray:
        dqj = self.observation["dq"][self._wbc_body_indices].copy()
        dqj_policy = dqj[self.obs_reorder]
        # Apply scale if specified
        for term in self.io_config["observations"]["policy"]:
            if term["name"] in ("joint_vel_rel", "joint_vel"):
                scale = term.get("overloads", {}).get("scale")
                if scale is not None:
                    dqj_policy = dqj_policy * scale
                break
        return dqj_policy.astype(np.float32)

    def _obs_last_action(self) -> np.ndarray:
        return self.last_action_raw.copy()

    # ─── Policy interface ────────────────────────────────────────────

    def set_observation(self, observation: dict[str, Any]):
        self.observation = observation

    def set_use_teleop_policy_cmd(self, use_teleop_policy_cmd: bool):
        self.use_teleop_policy_cmd = use_teleop_policy_cmd

    def set_goal(self, goal: dict[str, Any]):
        if "toggle_policy_action" in goal:
            if goal["toggle_policy_action"]:
                self.use_policy_action = not self.use_policy_action
                if not self.use_policy_action:
                    self._was_active = False
                    self._active_step_count = 0

    def get_action(
        self,
        time: Optional[float] = None,
        arms_target_pose: Optional[np.ndarray] = None,
        base_height_command: Optional[np.ndarray] = None,
        torso_orientation_rpy: Optional[np.ndarray] = None,
        interpolated_navigate_cmd: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        if self.observation is None:
            raise ValueError("No observation set. Call set_observation() first.")

        # Update velocity command source from external commands
        if self.velocity_cmd is not None and self.use_teleop_policy_cmd:
            if interpolated_navigate_cmd is not None:
                self.velocity_cmd.set_from_navigate_cmd(interpolated_navigate_cmd)
            if base_height_command is not None:
                h = base_height_command[0] if hasattr(base_height_command, "__len__") else base_height_command
                self.velocity_cmd.set_height_command(h)

        # When policy is inactive, pass through current joint state without
        # running inference or advancing the motion tracker.
        if not self.use_policy_action:
            if self.is_whole_body:
                return {"q": self.observation["q"].copy()}
            else:
                lower_body_indices = self.robot_model.get_joint_group_indices("lower_body")
                return {
                    "body_action": (
                        self.observation["q"][lower_body_indices].copy(),
                        np.zeros(len(lower_body_indices), dtype=np.float32),
                        np.zeros(len(lower_body_indices), dtype=np.float32),
                    )
                }

        # On first activation, reinitialize motion tracker heading and reset state
        if not self._was_active:
            self._was_active = True
            self.last_action_raw[:] = 0.0
            if self.motion_tracker is not None:
                self.motion_tracker.time_step = 0
                base_quat = self.observation["floating_base_pose"][3:7].copy()
                self.motion_tracker.reinitialize_heading()
                # Trigger heading init with current base quat
                self.motion_tracker.compute_anchor_ori_b(base_quat)
            print("G1AgilePolicy: policy activated, motion tracker reset")

        # Assemble observation vector
        obs_parts = []
        for name, dim, fn in self._obs_dispatch:
            val = fn()
            if val.shape[0] != dim:
                raise RuntimeError(
                    f"Observation '{name}' expected dim {dim}, got {val.shape[0]}"
                )
            obs_parts.append(val)
        obs_vec = np.concatenate(obs_parts).astype(np.float32)

        # Debug: print observation details on first few active steps
        if self._active_step_count < 3:
            print(f"\n=== Active step {self._active_step_count} observations ===")
            offset = 0
            for name, dim, _ in self._obs_dispatch:
                vals = obs_vec[offset:offset + dim]
                print(f"  {name}[{dim}]: min={vals.min():.4f} max={vals.max():.4f} "
                      f"first5={vals[:5].tolist()}")
                offset += dim
            print(f"  floating_base_pose: {self.observation['floating_base_pose']}")
            print(f"  floating_base_vel:  {self.observation['floating_base_vel']}")

        # ONNX inference
        obs_input = obs_vec[np.newaxis, :]
        outputs = self._ort_session.run(
            [self._ort_output_name], {self._ort_input_name: obs_input}
        )
        action_raw = outputs[0].squeeze().astype(np.float32)
        self.last_action_raw = action_raw.copy()

        # Advance motion tracker ONLY when policy is active
        if self.motion_tracker is not None:
            self.motion_tracker.step()

        if self._active_step_count < 3:
            target_q_debug = action_raw * self.action_scale + self.action_offset
            print(f"  action_raw first5:    {action_raw[:5].tolist()}")
            print(f"  target_q_policy first5: {target_q_debug[:5].tolist()}")
        self._active_step_count += 1

        target_q_policy = action_raw * self.action_scale + self.action_offset

        if self.is_whole_body:
            # Copy current full q, then overwrite body joints with policy output
            full_q = self.observation["q"].copy()
            for act_idx in range(self.num_actions):
                wbc_pos = self.act_to_wbc_pos[act_idx]
                if wbc_pos >= 0:
                    full_q[self._wbc_body_indices[wbc_pos]] = target_q_policy[act_idx]
            return {"q": full_q}
        else:
            # Lower-body only: map action joints to lower body positions
            lower_body_indices = self.robot_model.get_joint_group_indices("lower_body")
            cmd_q = self.observation["q"][lower_body_indices].copy()

            dof_to_name = {
                idx: name
                for name, idx in self.robot_model.joint_to_dof_index.items()
            }
            lower_names = [dof_to_name[i] for i in lower_body_indices]

            for act_idx, act_jname in enumerate(self.action_joint_names):
                if act_jname in lower_names:
                    lb_idx = lower_names.index(act_jname)
                    cmd_q[lb_idx] = target_q_policy[act_idx]

            cmd_dq = np.zeros(len(lower_body_indices), dtype=np.float32)
            cmd_tau = np.zeros(len(lower_body_indices), dtype=np.float32)
            return {"body_action": (cmd_q, cmd_dq, cmd_tau)}

    def handle_keyboard_button(self, key):
        if key == "]":
            self.use_policy_action = True
        elif key == "o":
            self.use_policy_action = False
            self._was_active = False
            self._active_step_count = 0

        # Motion tracker controls
        if self.motion_tracker is not None:
            if key == "q":
                self.motion_tracker.adjust_delta_heading(0.1)
            elif key == "e":
                self.motion_tracker.adjust_delta_heading(-0.1)
            elif key == "r":
                self.motion_tracker.reinitialize_heading()
                print("Heading reinitialized")

        # Velocity command controls
        if self.velocity_cmd is not None:
            if key == "w":
                self.velocity_cmd._command[0] += 0.2
            elif key == "s":
                self.velocity_cmd._command[0] -= 0.2
            elif key == "a":
                self.velocity_cmd._command[1] += 0.2
            elif key == "d":
                self.velocity_cmd._command[1] -= 0.2
            elif key == "q":
                self.velocity_cmd._command[2] += 0.2
            elif key == "e":
                self.velocity_cmd._command[2] -= 0.2
            elif key == "z":
                self.velocity_cmd._command[:3] = 0.0

        if key:
            print(f"G1AgilePolicy: use_policy_action={self.use_policy_action}")

    def reset(self):
        self.last_action_raw[:] = 0.0
        self._was_active = False
        self._active_step_count = 0
        if self.motion_tracker is not None:
            self.motion_tracker.time_step = 0
            self.motion_tracker.reinitialize_heading()

    def activate_policy(self):
        self.use_policy_action = True
