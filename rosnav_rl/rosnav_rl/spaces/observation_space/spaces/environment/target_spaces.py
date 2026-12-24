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
    """Target position in the grasp frame, its length saturated by tanh(d / max_reach)."""

    name = "TargetPositionSpace"
    requires = {"gripper_target_relative_pose": RelativePose3D}

    def __init__(self, max_reach: float, *args: Any, **kwargs: Any) -> None:
        self._max_reach = max_reach
        super().__init__(*args, **kwargs)

    def get_gym_space(self) -> spaces.Box:
        return spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(
        self,
        gripper_target_relative_pose: RelativePose3D,
        *args: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        position = gripper_target_relative_pose[:3]
        distance = float(np.linalg.norm(position))

        if distance < 1e-6:
            return np.zeros(3, dtype=np.float32)

        scale = np.tanh(distance / self._max_reach) / distance
        return (position * scale).astype(np.float32)


@SpaceFactory.register(auto_name=True, category=SpaceCategory.ENVIRONMENT)
class TargetOrientationSpace(BaseObservationSpace):
    """Target orientation in the grasp frame as a rotation vector over pi."""

    name = "TargetOrientationSpace"
    requires = {"gripper_target_relative_pose": RelativePose3D}

    def get_gym_space(self) -> spaces.Box:
        return spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    @BaseObservationSpace.apply_normalization
    def encode_observation(
        self,
        gripper_target_relative_pose: RelativePose3D,
        *args: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        rotvec = R.from_quat(gripper_target_relative_pose[3:7]).as_rotvec()
        return (rotvec / np.pi).astype(np.float32)
