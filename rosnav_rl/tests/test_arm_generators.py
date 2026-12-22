"""Arm goal generators: target pose in the grasp frame, and its distance/angle metrics."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from rosnav_rl.observations.data_sources.generators import (
    GraspDistanceAngleGenerator,
    GripperTargetRelativePoseGenerator,
)
from rosnav_rl.observations.utils.types import ManipulationTarget

EPS = 0.05
TARGET = "cube"


def quat_axis(axis: str, angle: float) -> list[float]:
    half = angle / 2.0
    s, c = np.sin(half), np.cos(half)
    return {
        "x": [s, 0.0, 0.0, c],
        "y": [0.0, s, 0.0, c],
        "z": [0.0, 0.0, s, c],
    }[axis]


def pose(xyz, quat=(0.0, 0.0, 0.0, 1.0)) -> np.ndarray:
    return np.array([*xyz, *quat], dtype=np.float32)


def target(target_pose=None) -> ManipulationTarget:
    return ManipulationTarget(target_object_name=TARGET, target_object_pose=target_pose)


def relative_with_target(gen, grasp_point, manipulation_target) -> np.ndarray:
    result = gen.get_observation({"grasp_point": grasp_point, "manipulation_target": manipulation_target})
    assert result is not None
    return np.asarray(result)


def relative(gen, grasp_point, target_pose) -> np.ndarray:
    return relative_with_target(gen, grasp_point, target(target_pose))


def metrics(gen, relative_pose) -> np.ndarray:
    result = gen.get_observation({"gripper_target_relative_pose": relative_pose})
    assert result is not None
    return np.asarray(result)


def relative_generator(**kwargs) -> GripperTargetRelativePoseGenerator:
    return GripperTargetRelativePoseGenerator(name="gripper_target_relative_pose", **kwargs)


def metric_generator() -> GraspDistanceAngleGenerator:
    return GraspDistanceAngleGenerator(name="grasp_dist_angle")


# ---------------------------------------------------------------------------
# GripperTargetRelativePoseGenerator
# ---------------------------------------------------------------------------


def test_position_is_the_target_offset_in_the_grasp_frame():
    result = relative(
        relative_generator(),
        pose((0.0, 0.0, 0.0)),
        pose((0.5, 0.0, 0.0)),
    )

    assert result.shape == (7,)
    np.testing.assert_allclose(result[:3], [0.5, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(result[3:7], [0.0, 0.0, 0.0, 1.0], atol=1e-6)


def test_position_rotates_with_the_grasp_frame():
    # Grasp frame turned +90 deg about z: world +x is the gripper's -y.
    result = relative(
        relative_generator(),
        pose((0.0, 0.0, 0.0), quat_axis("z", np.pi / 2)),
        pose((0.5, 0.0, 0.0)),
    )

    np.testing.assert_allclose(result[:3], [0.0, -0.5, 0.0], atol=1e-6)


def test_position_uses_the_translation_between_frames():
    result = relative(
        relative_generator(),
        pose((1.0, 0.0, 0.0)),
        pose((1.5, 0.0, 0.0)),
    )

    np.testing.assert_allclose(result[:3], [0.5, 0.0, 0.0], atol=1e-6)


def test_orientation_is_the_relative_rotation():
    result = relative(
        relative_generator(),
        pose((0.0, 0.0, 0.0), quat_axis("z", np.pi / 2)),
        pose((0.0, 0.0, 0.0)),
    )

    np.testing.assert_allclose(
        R.from_quat(result[3:7]).as_matrix(),
        R.from_euler("z", -np.pi / 2).as_matrix(),
        atol=1e-6,
    )


def test_aligned_frames_give_identity_orientation():
    result = relative(
        relative_generator(),
        pose((0.0, 0.0, 0.0), quat_axis("z", np.pi / 2)),
        pose((0.0, 0.0, 0.0), quat_axis("z", np.pi / 2)),
    )

    np.testing.assert_allclose(R.from_quat(result[3:7]).as_matrix(), np.eye(3), atol=1e-6)


def test_target_orientation_does_not_change_the_relative_position():
    grasp = pose((0.2, 0.1, 0.4), quat_axis("x", 0.3))
    upright = pose((0.5, 0.2, 0.6))
    flipped = pose((0.5, 0.2, 0.6), quat_axis("y", np.pi))

    gen = relative_generator()
    np.testing.assert_allclose(relative(gen, grasp, upright)[:3], relative(gen, grasp, flipped)[:3], atol=1e-6)


def test_epsilon_keeps_the_last_world_direction():
    gen = relative_generator(direction_epsilon=EPS)

    far = relative(gen, pose((0.0, 0.0, 0.0)), pose((1.0, 0.0, 0.0)))
    np.testing.assert_allclose(far[:3], [1.0, 0.0, 0.0], atol=1e-6)

    # Closer than epsilon and the gripper turned 90 deg: the remembered world +x
    # direction must be re-expressed in the new grasp frame.
    near = relative(
        gen,
        pose((0.0, 0.0, 0.0), quat_axis("z", np.pi / 2)),
        pose((0.01, 0.0, 0.0)),
    )
    np.testing.assert_allclose(near[:3], [0.0, -0.01, 0.0], atol=1e-6)


def test_without_a_seen_direction_the_target_goes_on_the_tool_axis():
    near = relative(
        relative_generator(direction_epsilon=EPS),
        pose((0.0, 0.0, 0.0)),
        pose((0.01, 0.0, 0.0)),
    )

    np.testing.assert_allclose(near[:3], [0.0, 0.0, 0.01], atol=1e-6)


def test_missing_target_or_pose_gives_the_neutral_relative_pose():
    gen = relative_generator()
    grasp = pose((0.0, 0.0, 0.0))

    np.testing.assert_allclose(relative_with_target(gen, grasp, None), gen.NEUTRAL)
    np.testing.assert_allclose(relative_with_target(gen, grasp, ManipulationTarget()), gen.NEUTRAL)
    np.testing.assert_allclose(
        relative_with_target(gen, grasp, ManipulationTarget(target_object_name=TARGET)), gen.NEUTRAL
    )


def test_missing_target_pose_clears_the_cached_approach_direction():
    gen = relative_generator(direction_epsilon=EPS)
    relative(gen, pose((0.0, 0.0, 0.0)), pose((1.0, 0.0, 0.0)))

    relative_with_target(gen, pose((0.0, 0.0, 0.0)), ManipulationTarget(target_object_name=TARGET))

    near = relative(gen, pose((0.0, 0.0, 0.0)), pose((0.01, 0.0, 0.0)))
    np.testing.assert_allclose(near[:3], [0.0, 0.0, 0.01], atol=1e-6)


# ---------------------------------------------------------------------------
# GraspDistanceAngleGenerator
# ---------------------------------------------------------------------------


def test_distance_and_approach_angle_come_from_the_relative_pose():
    # 3-4-5 triangle in x/y against z=0.5: distance sqrt(0.5), angle atan2(0.5, 0.5).
    rel = np.array([0.3, 0.4, 0.5, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    result = metrics(metric_generator(), rel)

    assert result.shape == (2,)
    np.testing.assert_allclose(result, [np.sqrt(0.5), np.pi / 4], atol=1e-6)


def test_approach_angle_is_zero_on_the_tool_axis():
    rel = np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    np.testing.assert_allclose(metrics(metric_generator(), rel), [0.5, 0.0], atol=1e-6)


def test_approach_angle_is_right_angled_to_the_tool_axis():
    rel = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    np.testing.assert_allclose(metrics(metric_generator(), rel), [0.5, np.pi / 2], atol=1e-6)


def test_target_orientation_is_ignored():
    upright = np.array([0.3, 0.4, 0.5, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    flipped = np.array([0.3, 0.4, 0.5, *quat_axis("y", np.pi)], dtype=np.float32)

    gen = metric_generator()
    np.testing.assert_allclose(metrics(gen, upright), metrics(gen, flipped), atol=1e-6)


def test_zero_distance_is_neutral():
    np.testing.assert_allclose(
        metrics(metric_generator(), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
        [0.0, 0.0],
        atol=1e-6,
    )


def test_missing_relative_pose_is_neutral():
    result = metric_generator().get_observation({"gripper_target_relative_pose": None})

    assert result is not None
    np.testing.assert_allclose(result, [0.0, 0.0], atol=1e-6)


def test_metrics_stay_neutral_inside_the_epsilon_without_a_seen_direction():
    gen = metric_generator()
    rel = relative(
        relative_generator(direction_epsilon=EPS),
        pose((0.0, 0.0, 0.0)),
        pose((0.01, 0.0, 0.0)),
    )

    np.testing.assert_allclose(metrics(gen, rel), [0.01, 0.0], atol=1e-6)
