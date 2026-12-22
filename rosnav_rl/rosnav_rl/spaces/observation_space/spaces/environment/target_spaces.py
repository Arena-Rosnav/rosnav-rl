from typing import Any

import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation as R

from rosnav_rl.observations.utils.types import RelativePose3D
from rosnav_rl.spaces.observation_space.observation_space_factory import SpaceFactory
from rosnav_rl.spaces.observation_space.space_categories import SpaceCategory
from rosnav_rl.spaces.observation_space.spaces.base_observation_space import (
    BaseObservationSpace,
)


@SpaceFactory.register(auto_name=True, category=SpaceCategory.ENVIRONMENT)
class TargetPositionSpace(BaseObservationSpace):
    """Observation space representing the target position relative to the grasp frame.

    This class defines a 3D observation space containing the relative position
    (x, y, z) of the target from the gripper's perspective. The position is
    normalized using the maximum reach parameter, with its magnitude smoothly
    saturated to the range [0, 1] using the hyperbolic tangent function.
    """

    name = "TargetPositionSpace"
    requires = {"gripper_target_relative_pose": RelativePose3D}

    def __init__(self, max_reach: float, *args: Any, **kwargs: Any) -> None:
        self._max_reach = max_reach
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Box:
        """Returns the Gym space for the target position observation.

        Returns:
            spaces.Box: A 3D continuous observation space with values in [-1, 1].
        """
        return spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(
        self,
        gripper_target_relative_pose: RelativePose3D,
        *args: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        """Encodes the target position relative to the grasp frame.

        Args:
            gripper_target_relative_pose: Relative pose of the target in the grasp frame.
                - Shape: (7,) - [x, y, z, qx, qy, qz, qw]
                - Dtype: np.float32
                - Units: Meters for position, unitless for quaternion.
                - Coordinate frame: Grasp frame.
                - Example: [0.5, -0.2, 0.3, 0.0, 0.0, 0.0, 1.0]

        Returns:
            np.ndarray: (Normalized) Target position relative to the grasp frame.
                - Shape: (3,) - [x, y, z] coordinates.
                - Dtype: np.float32
                - Range: [-1, 1] for each component.
                - Units: Dimensionless.
                - Example: [0.5, -0.2, 0.3] (normalized relative position).
        """
        position = gripper_target_relative_pose[:3]
        distance = float(np.linalg.norm(position))

        if distance < 1e-6:
            return np.zeros(3, dtype=np.float32)

        scale = np.tanh(distance / self._max_reach) / distance
        return (position * scale).astype(np.float32)


@SpaceFactory.register(auto_name=True, category=SpaceCategory.ENVIRONMENT)
class TargetOrientationSpace(BaseObservationSpace):
    """Observation space representing the target orientation relative to the grasp frame.

    This class defines a 3D observation space containing the relative orientation
    of the target, represented as a rotation vector. The rotation vector is
    normalized by pi, bounding each component to the range [-1, 1].
    """

    name = "TargetOrientationSpace"
    requires = {"gripper_target_relative_pose": RelativePose3D}

    def get_gym_space(self) -> spaces.Box:
        """Returns the Gym space for the target orientation observation.

        Returns:
            spaces.Box: A 3D continuous observation space with values in [-1, 1].
        """
        return spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(
        self,
        gripper_target_relative_pose: RelativePose3D,
        *args: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        """Encodes the target orientation relative to the grasp frame.

        Args:
            gripper_target_relative_pose: Relative pose of the target in the grasp frame.
                - Shape: (7,) - [x, y, z, qx, qy, qz, qw]
                - Dtype: np.float32
                - Units: Meters for position, unitless for quaternion.
                - Coordinate frame: Grasp frame.
                - Example: [0.5, -0.2, 0.3, 0.0, 0.0, 0.7071, 0.7071]

        Returns:
            np.ndarray: (Normalized) Target orientation relative to the grasp frame.
                - Shape: (3,) - Rotation vector [rx, ry, rz].
                - Dtype: np.float32
                - Range: [-1, 1] for each component.
                - Units: Dimensionless (rotation vector divided by pi).
                - Example: [0.0, 0.0, 0.5] (rotation of approximately 90 degrees around z).
        """
        rotvec = R.from_quat(gripper_target_relative_pose[3:7]).as_rotvec()
        return (rotvec / np.pi).astype(np.float32)
