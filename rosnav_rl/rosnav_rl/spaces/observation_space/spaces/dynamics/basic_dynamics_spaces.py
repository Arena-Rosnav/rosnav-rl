"""Basic Dynamics Spaces

Standard dynamics-based observation spaces integrated into hierarchical architecture.
"""

from typing import Any

import numpy as np
from gymnasium import spaces

from rosnav_rl.observations.utils.types import (
    GraspState,
    GraspStateSpec,
    GripperState,
    JointStates,
    RobotActionVector,
    SubgoalRelativePosition,
)
from rosnav_rl.spaces.observation_space.observation_space_factory import SpaceFactory
from rosnav_rl.spaces.observation_space.space_categories import SpaceCategory

from ..base_observation_space import BaseObservationSpace


@SpaceFactory.register(auto_name=True, category=SpaceCategory.DYNAMICS)
class LastActionSpace(BaseObservationSpace):
    """
    Original observation space representing the last action taken by the agent.

    This space captures the previous action (linear and angular velocities) to provide
    the agent with information about its recent control decisions.
    """

    name = "LastActionSpace"
    requires = {
        "last_action": RobotActionVector,  # Last action taken by the agent
    }

    def __init__(
        self,
        min_linear_vel: float,
        max_linear_vel: float,
        min_angular_vel: float,
        max_angular_vel: float,
        min_translational_vel: float = 0.0,
        max_translational_vel: float = 0.0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._min_linear_vel = min_linear_vel
        self._max_linear_vel = max_linear_vel
        self._min_translational_vel = min_translational_vel
        self._max_translational_vel = max_translational_vel
        self._min_angular_vel = min_angular_vel
        self._max_angular_vel = max_angular_vel
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Space:
        """
        Returns the Gym observation space for the last action.

        Returns:
            spaces.Space: The Gym observation space.
        """
        # Check if translational velocity is used (holonomic robot)
        if self._min_translational_vel != 0.0 or self._max_translational_vel != 0.0:
            # 3D action space: [linear_vel, translational_vel, angular_vel]
            return spaces.Box(
                low=np.array(
                    [
                        self._min_linear_vel,
                        self._min_translational_vel,
                        self._min_angular_vel,
                    ]
                ),
                high=np.array(
                    [
                        self._max_linear_vel,
                        self._max_translational_vel,
                        self._max_angular_vel,
                    ]
                ),
                dtype=np.float32,
            )
        else:
            # 2D action space: [linear_vel, angular_vel] (differential drive)
            return spaces.Box(
                low=np.array([self._min_linear_vel, self._min_angular_vel]),
                high=np.array([self._max_linear_vel, self._max_angular_vel]),
                dtype=np.float32,
            )

    @BaseObservationSpace.apply_normalization
    def encode_observation(self, last_action: RobotActionVector, *args: Any, **kwargs: Any) -> RobotActionVector:
        """
        Encodes the last action observation.

        Args:
            last_action: Robot action command vector (last executed action)
                - Shape: (2,) or (3,)
                - Dtype: np.float32
                - Units: [m/s, rad/s] or [m/s, m/s, rad/s]
                - Format: 2D: [linear_vel, angular_vel], 3D: [linear_vel, translational_vel, angular_vel]
                - Example: [0.5, 0.2] (differential drive) or [0.5, 0.1, 0.2] (holonomic)

        Returns:
            RobotActionVector: (Normalized) Robot action command vector (last executed action).
                - Shape: (2,) or (3,)
                - Dtype: np.float32
                - Units: [m/s, rad/s] or [m/s, m/s, rad/s]
                - Format: 2D: [linear_vel, angular_vel], 3D: [linear_vel, translational_vel, angular_vel]
                - Example: [0.5, 0.2] (differential drive) or [0.5, 0.1, 0.2] (holonomic)
        """
        return last_action


@SpaceFactory.register(auto_name=True, category=SpaceCategory.DYNAMICS)
class SubgoalInRobotFrameSpace(BaseObservationSpace):
    """Original observation space representing the subgoal position in the robot's coordinate frame.

    This class defines a 2D observation space that contains the relative position (x, y) of
    the subgoal from the robot's perspective. The values are bounded by the maximum distance
    parameter.
    """

    name = "SubgoalInRobotFrameSpace"
    requires = {
        "subgoal_in_robot_frame": SubgoalRelativePosition,  # Subgoal position in robot's local coordinate frame
    }

    def __init__(self, subgoal_max_dist: float = 5, *args: Any, **kwargs: Any) -> None:
        self._max_dist = subgoal_max_dist
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Space:
        """
        Returns the Gym space for the subgoal observation.

        Returns:
            spaces.Space: The Gym space for the subgoal observation.
        """
        return spaces.Box(
            low=np.array([-self._max_dist, -self._max_dist]),
            high=np.array([self._max_dist, self._max_dist]),
            dtype=np.float32,
        )

    @BaseObservationSpace.apply_normalization
    def encode_observation(
        self, subgoal_in_robot_frame: SubgoalRelativePosition, *args: Any, **kwargs: Any
    ) -> SubgoalRelativePosition:
        """
        Encodes the subgoal observation in robot frame.

        Args:
            subgoal_in_robot_frame: Subgoal position in robot's local coordinate frame
                - Shape: (2,) - [x, y] coordinates
                - Dtype: np.float32
                - Units: meters
                - Range: [-subgoal_max_dist, subgoal_max_dist] for both x and y
                - Coordinate frame: x=forward/backward, y=left/right from robot perspective
                - Example: [2.5, -1.3] (2.5m forward, 1.3m to the right)

        Returns:
            SubgoalRelativePosition: (Normalized) Subgoal position in robot's local coordinate frame.
                - Shape: (2,) - [x, y] coordinates
                - Dtype: np.float32
                - Units: meters
                - Range: [-subgoal_max_dist, subgoal_max_dist] for both x and y
                - Coordinate frame: x=forward/backward, y=left/right from robot perspective
                - Example: [2.5, -1.3] (2.5m forward, 1.3m to the right)
        """
        return subgoal_in_robot_frame


def _joint_vector(joint_states: JointStates, joint_names: list[str], key: str, space_name: str) -> np.ndarray:
    missing = [name for name in joint_names if name not in joint_states]
    if missing:
        raise KeyError(f"{space_name}: joint_states is missing {missing}; got {sorted(joint_states)}")
    return np.array([joint_states[joint_name][key] for joint_name in joint_names], dtype=np.float32)


@SpaceFactory.register(auto_name=True, category=SpaceCategory.DYNAMICS)
class ArmJointPositionSpace(BaseObservationSpace):
    """Arm joint positions in rad, bounded by the joint position limits."""

    name = "ArmJointPositionSpace"
    requires = {"joint_states": JointStates}

    def __init__(
        self,
        arm_joint_names: list[str],
        arm_position_limits: list[tuple[float, float]],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._joint_names = list(arm_joint_names)
        self._limits = np.asarray(arm_position_limits, dtype=np.float32)
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Box:
        return spaces.Box(low=self._limits[:, 0], high=self._limits[:, 1], dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(self, joint_states: JointStates, *args: Any, **kwargs: Any) -> np.ndarray:
        return _joint_vector(joint_states, self._joint_names, "position", self.name)


@SpaceFactory.register(auto_name=True, category=SpaceCategory.DYNAMICS)
class ArmJointVelocitySpace(BaseObservationSpace):
    """Arm joint velocities in rad/s, bounded by the joint velocity limits."""

    name = "ArmJointVelocitySpace"
    requires = {"joint_states": JointStates}

    def __init__(
        self,
        arm_joint_names: list[str],
        arm_velocity_limits: list[float],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._joint_names = list(arm_joint_names)
        self._limits = np.asarray(arm_velocity_limits, dtype=np.float32)
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Box:
        return spaces.Box(low=-self._limits, high=self._limits, dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(self, joint_states: JointStates, *args: Any, **kwargs: Any) -> np.ndarray:
        return _joint_vector(joint_states, self._joint_names, "velocity", self.name)


@SpaceFactory.register(auto_name=True, category=SpaceCategory.DYNAMICS)
class GripperStateSpace(BaseObservationSpace):
    """Gripper opening, effort, stalled and reached_goal, each in [0, 1]."""

    name = "GripperStateSpace"
    requires = {"gripper_state": GripperState}

    def __init__(
        self,
        gripper_positions: dict[str, float],
        gripper_max_effort: float,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._closed = float(gripper_positions["close"])
        self._span = float(gripper_positions["open"]) - self._closed
        self._max_effort = float(gripper_max_effort)
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Box:
        return spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(self, gripper_state: GripperState, *args: Any, **kwargs: Any) -> np.ndarray:
        opening = (gripper_state["position"] - self._closed) / self._span if self._span else 0.0
        effort = gripper_state["effort"] / self._max_effort if self._max_effort else 0.0
        return np.array(
            [
                np.clip(opening, 0.0, 1.0),
                np.clip(effort, 0.0, 1.0),
                float(gripper_state["stalled"]),
                float(gripper_state["reached_goal"]),
            ],
            dtype=np.float32,
        )


@SpaceFactory.register(auto_name=True, category=SpaceCategory.DYNAMICS)
class GraspStateSpace(BaseObservationSpace):
    """1 while the gripper grasps an object, else 0."""

    name = "GraspStateSpace"
    requires = {"grasp_state": GraspStateSpec}

    def get_gym_space(self) -> spaces.Box:
        return spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(self, grasp_state: GraspState, *args: Any, **kwargs: Any) -> np.ndarray:
        return np.array([float(grasp_state.grasping)], dtype=np.float32)
