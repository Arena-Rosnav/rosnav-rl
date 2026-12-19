from typing import Any

import gymnasium as gym
import torch as th
from torch import nn

from rosnav_rl.spaces.observation_space.spaces.dynamics import (
    ArmJointPositionSpace,
    ArmJointVelocitySpace,
    GraspStateSpace,
    GripperStateSpace,
    LastActionSpace,
)
from rosnav_rl.spaces.observation_space.spaces.environment import (
    TargetOrientationSpace,
    TargetPositionSpace,
)
from rosnav_rl.spaces.observation_space.spaces.navigation import DistAngleToSubgoalSpace
from rosnav_rl.spaces.observation_space.spaces.perception import LaserScanSpace, ReducedLaserScanSpace, RGBSpace

from .base_extractor import RosnavBaseExtractor, TensorDict, space_shape


class EXTRACTOR_1(RosnavBaseExtractor):
    """
    Feature extractor class that extracts features from observations for the EXTRACTOR_1 model.

    Args:
        observation_space (gym.spaces.Box): The observation space.
        observation_space_manager (ObservationSpaceManager): The observation space manager.
        features_dim (int): The dimension of the extracted features. Default is 128.
        stack_size (bool): Whether the observations are stacked. Default is False.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        self._laser_key = (
            LaserScanSpace.name if LaserScanSpace.name in observation_space else ReducedLaserScanSpace.name
        )
        self._laser_size, self._goal_size, self._last_action_size = (
            space_shape(observation_space[self._laser_key])[-1],
            space_shape(observation_space[DistAngleToSubgoalSpace.name])[-1],
            space_shape(observation_space[LastActionSpace.name])[-1],
        )

        self._stack_size = stack_size

        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 5, 2),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                self._features_dim,
            ),
            nn.ReLU(),
        )

    def get_input(self, observations: TensorDict) -> tuple[th.Tensor, ...]:
        if isinstance(observations, th.Tensor):
            raise NotImplementedError("Not implemented for th.Tensor.")
            # if observations.dim() == 2:
            #     laser_scan = observations[
            #         :, : -(self._goal_size + self._last_action_size)
            #     ].unsqueeze(1)
            #     goal = observations[
            #         :, self._laser_size : (self._laser_size + self._goal_size)
            #     ]
            #     last_action = observations[:, -self._last_action_size :]
            # else:
            #     laser_scan = observations[
            #         :, :, : -(self._goal_size + self._last_action_size)
            #     ]
            #     goal = observations[
            #         :, :, self._laser_size : (self._laser_size + self._goal_size)
            #     ].flatten(1, 2)
            #     last_action = observations[:, :, -self._last_action_size :].flatten(
            #         1, 2
            #     )
        elif isinstance(observations, dict):
            laser_scan = observations[self._laser_key]
            goal = observations[DistAngleToSubgoalSpace.name]
            last_action = observations[LastActionSpace.name]
        else:
            raise ValueError("Invalid input type.")

        return laser_scan, goal, last_action

    def process_input(self, *observations: th.Tensor) -> tuple[th.Tensor, ...]:
        def add_time_dimension(obs: th.Tensor) -> th.Tensor:
            if self._stack_size == 1:
                return obs.unsqueeze(1)
            return obs

        return tuple([add_time_dimension(obs) for obs in observations])

    def forward(self, observations: TensorDict) -> th.Tensor:
        """
        Forward pass of the feature extractor.

        Args:
            observations (th.Tensor): The input observations.

        Returns:
            th.Tensor: The extracted features by the network.
        """
        laser_scan, goal, last_action = self.process_input(*self.get_input(observations))

        cnn_features = self.cnn(laser_scan)
        extracted_features = th.cat((cnn_features, goal.flatten(1, 2), last_action.flatten(1, 2)), 1)
        return self.fc(extracted_features)


class EXTRACTOR_2(EXTRACTOR_1):
    """
    Feature extractor class that extends EXTRACTOR_1.

    Args:
        observation_space (gym.spaces.Box): The observation space.
        observation_space_manager (ObservationSpaceManager): The observation space manager.
        features_dim (int, optional): The dimension of the extracted features. Defaults to 128.
        stack_size (bool, optional): Whether to use stacked observations. Defaults to False.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 5, 2),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, 2),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                self._laser_size,
            ),
            nn.ReLU(),
        )


class EXTRACTOR_3(EXTRACTOR_1):
    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 5, 2),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, 2),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                256,
            ),
            nn.ReLU(),
            nn.Linear(256, self._features_dim),
            nn.ReLU(),
        )


class EXTRACTOR_4(EXTRACTOR_1):
    """
    Feature extractor class that extends EXTRACTOR_1.

    Args:
        observation_space (gym.spaces.Box): The observation space.
        observation_space_manager (ObservationSpaceManager): The observation space manager.
        features_dim (int, optional): The dimension of the extracted features. Defaults to 128.
        stack_size (bool, optional): Whether to use stacked observations. Defaults to False.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 9, 4),
            nn.ReLU(),
            nn.Conv1d(64, 128, 6, 4),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                256,
            ),
            nn.ReLU(),
            nn.Linear(256, self._features_dim),
            nn.ReLU(),
        )


class EXTRACTOR_5(EXTRACTOR_1):
    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                256,
            ),
            nn.ReLU(),
            nn.Linear(256, self._features_dim),
            nn.ReLU(),
        )


class EXTRACTOR_5_extended(EXTRACTOR_1):
    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                512,
            ),
            nn.ReLU(),
            nn.Linear(512, self._features_dim),
            nn.ReLU(),
        )


class EXTRACTOR_6(EXTRACTOR_1):
    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 4, 2),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                256,
            ),
            nn.ReLU(),
            nn.Linear(256, self._features_dim),
            nn.ReLU(),
        )


class EXTRACTOR_7(EXTRACTOR_1):
    """
    Feature extractor class that implements a specific network architecture (EXTRACTOR_7).

    Args:
        observation_space (gym.spaces.Box): The observation space of the environment.
        observation_space_manager (ObservationSpaceManager): The observation space manager.
        features_dim (int, optional): The dimensionality of the extracted features. Defaults to 128.
        stack_size (bool, optional): Whether to use stacked observations. Defaults to False.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[-1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                256,
            ),
            nn.ReLU(),
            nn.Linear(256, self._features_dim),
            nn.ReLU(),
        )


class EXTRACTOR_8(EXTRACTOR_1):
    """
    Feature extractor class that implements a specific network architecture (EXTRACTOR_8).

    Args:
        observation_space (gym.spaces.Box): The observation space of the environment.
        observation_space_manager (ObservationSpaceManager): The observation space manager.
        features_dim (int, optional): The dimensionality of the extracted features. Defaults to 128.
        stack_size (bool, optional): Whether to use stacked observations. Defaults to False.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Attributes:
        cnn (nn.Sequential): The convolutional neural network.
        fc (nn.Sequential): The fully connected layers.

    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 8, 4),
            nn.ReLU(),
            nn.Conv1d(64, 64, 4, 2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                256,
            ),
            nn.ReLU(),
            nn.Linear(256, self._features_dim),
            nn.ReLU(),
        )


class EXTRACTOR_9(EXTRACTOR_1):
    """
    Feature extractor class that implements a specific network architecture (EXTRACTOR_9).

    Args:
        observation_space (gym.spaces.Box): The observation space of the environment.
        observation_space_manager (ObservationSpaceManager): The observation space manager.
        features_dim (int, optional): The dimensionality of the extracted features. Defaults to 128.
        stack_size (bool, optional): Whether to use stacked observations. Defaults to False.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Attributes:
        cnn (nn.Sequential): The convolutional neural network.
        fc (nn.Sequential): The fully connected layers.

    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 8, 4),
            nn.ReLU(),
            nn.Conv1d(64, 64, 4, 2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            desired_shape = (1, self._stack_size, self._laser_size)
            tensor_forward = th.randn(desired_shape)
            n_flatten = self.cnn(tensor_forward).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(
                n_flatten + (self._goal_size + self._last_action_size) * self._stack_size,
                self._features_dim,
            ),
            nn.ReLU(),
        )


class EXTRACTOR_10(EXTRACTOR_5):
    """
    Feature extractor class that implements a specific network architecture (EXTRACTOR_10).

    Args:
        observation_space (gym.spaces.Box): The observation space of the environment.
        observation_space_manager (ObservationSpaceManager): The observation space manager.
        features_dim (int, optional): The dimensionality of the extracted features. Defaults to 128.
        stack_size (bool, optional): Whether to use stacked observations. Defaults to False.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ):

        (self._img_num, self._img_c, self._img_h, self._img_w) = space_shape(observation_space[RGBSpace.name])

        super().__init__(observation_space, features_dim, stack_size, *args, **kwargs)

    def _setup_network(self):
        self.cnn = nn.Sequential(
            nn.Conv1d(self._stack_size, 32, 8, 4),
            nn.ReLU(),
            nn.Conv1d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv1d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.img_cnn = nn.Sequential(
            nn.Conv2d(self._img_c, 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        with th.no_grad():
            n_laser = self.cnn(th.randn(1, self._stack_size, self._laser_size)).shape[-1]
            n_img = self.img_cnn(th.randn(1, self._img_c, self._img_h, self._img_w)).shape[-1]
        self.fc = nn.Sequential(
            nn.Linear(
                n_laser + n_img * self._img_num + (self._goal_size + self._last_action_size) * self._stack_size, 256
            ),
            nn.ReLU(),
            nn.Linear(256, self._features_dim),
            nn.ReLU(),
        )

    def get_input(self, observations: TensorDict) -> tuple[th.Tensor, ...]:
        laser, goal, last_action = super().get_input(observations)
        images = observations[RGBSpace.name]
        return laser, goal, last_action, images

    def forward(self, observations: TensorDict) -> th.Tensor:
        laser, goal, last_action, images = self.get_input(observations)
        laser, goal, last_action = self.process_input(laser, goal, last_action)
        n, c = images.shape[:2]
        img_feat = self.img_cnn(images.float().reshape(n * c, self._img_c, self._img_h, self._img_w))
        img_feat = img_feat.reshape(n, c * img_feat.shape[-1])
        feats = [self.cnn(laser), img_feat, goal.flatten(1, 2), last_action.flatten(1, 2)]
        return self.fc(th.cat(feats, 1))


class EXTRACTOR_ARM(RosnavBaseExtractor):
    REQUIRED_OBSERVATIONS = [
        ArmJointPositionSpace,
        ArmJointVelocitySpace,
        GraspStateSpace,
        GripperStateSpace,
        TargetPositionSpace,
        TargetOrientationSpace,
    ]

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 128,
        stack_size: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> None:

        self._features_dim = features_dim
        self._stack_size = stack_size

        self._keys = [obs.name for obs in self.REQUIRED_OBSERVATIONS]
        missing = [key for key in self._keys if key not in observation_space]
        if missing:
            raise KeyError(f"EXTRACTOR_ARM requires {missing}; available: {sorted(observation_space.spaces)}")

        self._obs_sizes = {key: space_shape(observation_space[key])[-1] for key in self._keys}
        self._input_dim = sum(self._obs_sizes.values()) * stack_size

        super().__init__(
            observation_space=observation_space,
            features_dim=features_dim,
            stack_size=stack_size,
        )

    def _setup_network(self):
        self.net = nn.Sequential(
            nn.Linear(self._input_dim, self._features_dim),
            nn.ReLU(),
            nn.Linear(self._features_dim, self._features_dim),
            nn.ReLU(),
        )

    def get_input(self, observations: TensorDict) -> tuple[th.Tensor, ...]:
        if isinstance(observations, dict):
            input = tuple(observations[key] for key in self._keys)
        else:
            raise ValueError("Invalid input type.")

        return input

    def process_input(self, *observations: th.Tensor) -> tuple[th.Tensor, ...]:
        def add_time_dimension(obs: th.Tensor) -> th.Tensor:
            if self._stack_size == 1:
                return obs.unsqueeze(1)
            return obs

        return tuple([add_time_dimension(obs) for obs in observations])

    def forward(self, observations: TensorDict) -> th.Tensor:
        processed_inputs = self.process_input(*self.get_input(observations))
        flattened_inputs = [obs.flatten(1) for obs in processed_inputs]
        concatenated = th.cat(flattened_inputs, dim=1)
        return self.net(concatenated)
