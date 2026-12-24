"""Dynamics Spaces - Production Ready & Legacy

This module contains both production-ready and legacy dynamics observation spaces.

Production Spaces:
    - MotionStateSpace: Motion state with stability metrics
    - KinematicStateSpace: Kinematic state representation
    - TrajectoryStateSpace: Trajectory state with history

Legacy Spaces:
    - LastActionSpace: Original last action space
    - SubgoalInRobotFrameSpace: Subgoal in robot frame

Manipulation Spaces:
    - ArmJointPositionSpace: Arm joint positions from joint states
    - ArmJointVelocitySpace: Arm joint velocities from joint states
    - GripperStateSpace: Normalized gripper opening, effort and flags
    - GraspStateSpace: Whether the gripper currently grasps an object
"""

from .advanced_dynamics_spaces import (
    KinematicStateSpace,
    MotionStateSpace,
    TrajectoryStateSpace,
)
from .basic_dynamics_spaces import (
    ArmJointPositionSpace,
    ArmJointVelocitySpace,
    GraspStateSpace,
    GripperStateSpace,
    LastActionSpace,
    SubgoalInRobotFrameSpace,
)

__all__ = [
    "LastActionSpace",
    "SubgoalInRobotFrameSpace",
    "MotionStateSpace",
    "KinematicStateSpace",
    "TrajectoryStateSpace",
    "ArmJointPositionSpace",
    "ArmJointVelocitySpace",
    "GraspStateSpace",
    "GripperStateSpace",
]
