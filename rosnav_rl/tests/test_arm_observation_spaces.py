"""Arm, gripper, grasp, and target observation spaces encode raw state and normalize against their bounds."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest
import torch

from rosnav_rl.model.stable_baselines3.policy.agent_factory import AgentFactory
from rosnav_rl.model.stable_baselines3.policy.feature_extractors.classic import EXTRACTOR_ARM
from rosnav_rl.observations.utils.types import GraspState
from rosnav_rl.spaces.observation_space.spaces.dynamics.basic_dynamics_spaces import (
    ArmJointPositionSpace,
    ArmJointVelocitySpace,
    GraspStateSpace,
    GripperStateSpace,
)
from rosnav_rl.spaces.observation_space.spaces.environment.target_spaces import (
    TargetOrientationSpace,
    TargetPositionSpace,
)


def test_arm_joint_position_space_reads_positions_in_joint_order_and_normalizes():
    space = ArmJointPositionSpace(
        arm_joint_names=["j1", "j2"],
        arm_position_limits=[(-1.0, 1.0), (-2.0, 0.0)],
    )
    assert space.shape == (2,)
    np.testing.assert_allclose(space.space.low, [-1.0, -2.0])
    np.testing.assert_allclose(space.space.high, [1.0, 0.0])

    state = {"j1": {"position": 0.25}, "j2": {"position": -0.5}}
    np.testing.assert_allclose(space.encode_observation(state), [0.25, -0.5])

    with pytest.raises(KeyError, match="ArmJointPositionSpace: joint_states is missing"):
        space.encode_observation({"j1": {"position": 0.0}})

    normalized = ArmJointPositionSpace(
        arm_joint_names=["j1", "j2"],
        arm_position_limits=[(-1.0, 1.0), (-2.0, 0.0)],
        normalize=True,
        normalizer="max_abs",
    )
    np.testing.assert_allclose(
        normalized.encode_observation({"j1": {"position": -1.0}, "j2": {"position": -2.0}}),
        [-1.0, -1.0],
    )
    np.testing.assert_allclose(
        normalized.encode_observation({"j1": {"position": 1.0}, "j2": {"position": 0.0}}),
        [1.0, 1.0],
    )


def test_arm_joint_velocity_space_bounds_and_normalizes_against_velocity_limits():
    space = ArmJointVelocitySpace(
        arm_joint_names=["j1", "j2"],
        arm_velocity_limits=[0.5, 2.0],
    )
    assert space.shape == (2,)
    np.testing.assert_allclose(space.space.low, [-0.5, -2.0])
    np.testing.assert_allclose(space.space.high, [0.5, 2.0])

    state = {"j1": {"velocity": 0.25}, "j2": {"velocity": -1.0}}
    np.testing.assert_allclose(space.encode_observation(state), [0.25, -1.0])

    normalized = ArmJointVelocitySpace(
        arm_joint_names=["j1", "j2"],
        arm_velocity_limits=[0.5, 2.0],
        normalize=True,
        normalizer="max_abs",
    )
    np.testing.assert_allclose(
        normalized.encode_observation({"j1": {"velocity": 0.5}, "j2": {"velocity": 2.0}}),
        [1.0, 1.0],
    )
    np.testing.assert_allclose(
        normalized.encode_observation({"j1": {"velocity": -0.5}, "j2": {"velocity": -2.0}}),
        [-1.0, -1.0],
    )


def test_gripper_state_space_normalizes_opening_and_effort_and_clips():
    space = GripperStateSpace(gripper_positions={"open": 0.0, "close": 0.8}, gripper_max_effort=20.0)
    assert space.shape == (4,)
    np.testing.assert_allclose(space.space.low, np.zeros(4))
    np.testing.assert_allclose(space.space.high, np.ones(4))

    state = {"position": 0.2, "effort": 5.0, "stalled": True, "reached_goal": False}
    np.testing.assert_allclose(space.encode_observation(state), [0.75, 0.25, 1.0, 0.0])
    np.testing.assert_allclose(
        space.encode_observation({"position": 1.0, "effort": -5.0, "stalled": False, "reached_goal": False}),
        [0.0, 0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        space.encode_observation({"position": -0.2, "effort": 100.0, "stalled": False, "reached_goal": False}),
        [1.0, 1.0, 0.0, 0.0],
    )

    zero_span = GripperStateSpace(gripper_positions={"open": 0.8, "close": 0.8}, gripper_max_effort=0.0)
    np.testing.assert_allclose(
        zero_span.encode_observation({"position": 0.3, "effort": 5.0, "stalled": True, "reached_goal": True}),
        [0.0, 0.0, 1.0, 1.0],
    )


def test_grasp_state_space_reports_whether_anything_is_grasped():
    space = GraspStateSpace()
    assert space.shape == (1,)
    np.testing.assert_allclose(space.encode_observation(GraspState()), [0.0])
    np.testing.assert_allclose(space.encode_observation(GraspState(other=("cube",))), [1.0])


def test_target_position_space_saturates_with_max_reach():
    space = TargetPositionSpace(max_reach=0.5)
    assert space.shape == (3,)
    np.testing.assert_allclose(space.encode_observation(np.zeros(7, dtype=np.float32)), [0.0, 0.0, 0.0])

    pose = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(space.encode_observation(pose), [math.tanh(1.0), 0.0, 0.0], atol=1e-6)


def test_target_orientation_space_normalizes_rotation_vector_by_pi():
    space = TargetOrientationSpace()
    assert space.shape == (3,)
    np.testing.assert_allclose(
        space.encode_observation(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        [0.0, 0.0, 0.0],
        atol=1e-6,
    )

    quarter_turn = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)],
        dtype=np.float32,
    )
    np.testing.assert_allclose(space.encode_observation(quarter_turn), [0.0, 0.0, 0.5], atol=1e-6)


def test_agent_7_arm_uses_the_arm_extractor_and_matching_observation_spaces():
    agent = AgentFactory.registry["AGENT_7_ARM"]
    assert agent.features_extractor_class is EXTRACTOR_ARM
    assert {space.__name__ for space in agent.observation_spaces} == {
        space.__name__ for space in EXTRACTOR_ARM.REQUIRED_OBSERVATIONS
    }


@pytest.mark.parametrize("stack_size", [1, 3])
def test_the_arm_extractor_reads_every_space_of_the_policy(stack_size):
    sizes = dict(zip((space.name for space in EXTRACTOR_ARM.REQUIRED_OBSERVATIONS), (6, 6, 1, 4, 3, 3), strict=True))
    shapes = {name: (size,) if stack_size == 1 else (stack_size, size) for name, size in sizes.items()}
    observation_space = gym.spaces.Dict({name: gym.spaces.Box(-1.0, 1.0, shape) for name, shape in shapes.items()})

    extractor = EXTRACTOR_ARM(observation_space, features_dim=16, stack_size=stack_size)
    features = extractor({name: torch.zeros(2, *shape) for name, shape in shapes.items()})

    assert features.shape == (2, 16)


def test_the_arm_extractor_names_a_missing_space():
    with pytest.raises(KeyError, match="GripperStateSpace"):
        EXTRACTOR_ARM(gym.spaces.Dict({"ArmJointPositionSpace": gym.spaces.Box(-1.0, 1.0, (6,))}))
