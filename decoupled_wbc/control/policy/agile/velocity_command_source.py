"""Velocity command source for locomotion policies.

Stores velocity/height commands from set_goal() or keyboard input
and provides them as the generated_commands observation.
"""

import numpy as np


class VelocityCommandSource:
    """Provides velocity-based commands for locomotion policies.

    The command vector format matches Agile's UniformVelocityBaseHeightCommand:
    [lin_vel_x, lin_vel_y, ang_vel_z, heading_error, base_height]
    but the exact shape is determined by the IO descriptor YAML.
    """

    def __init__(self, command_dim: int):
        self.command_dim = command_dim
        self._command = np.zeros(command_dim, dtype=np.float32)

    def get_command(self) -> np.ndarray:
        return self._command.copy()

    def set_velocity_command(
        self,
        lin_vel_x: float = 0.0,
        lin_vel_y: float = 0.0,
        ang_vel_z: float = 0.0,
    ):
        """Set velocity command from navigation input."""
        if self.command_dim >= 3:
            self._command[0] = lin_vel_x
            self._command[1] = lin_vel_y
            self._command[2] = ang_vel_z

    def set_from_navigate_cmd(self, navigate_cmd: np.ndarray):
        """Set from the interpolated navigate_cmd array."""
        n = min(len(navigate_cmd), self.command_dim)
        self._command[:n] = navigate_cmd[:n]

    def set_height_command(self, height: float):
        """Set base height command (if the command vector has a height slot)."""
        if self.command_dim >= 5:
            self._command[4] = height
        elif self.command_dim >= 4:
            self._command[3] = height
