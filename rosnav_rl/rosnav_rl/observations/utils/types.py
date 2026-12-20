"""
Rich type annotations for the observation system.

This module provides schema-based type annotations inspired by Albumentations,
offering rich metadata for observation data types used throughout the system.
The annotations include descriptions, shapes, units, constraints, and examples
to improve developer experience and documentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import arena_people_msgs.msg as arena_people_msgs
import numpy as np
import people_msgs.msg as people_msgs


# Schema-based data requirement specification (inspired by Albumentations)
@dataclass(frozen=True)
class DataSpec:
    """
    Schema for specifying data requirements with rich metadata.
    Similar to Albumentations' parameter specifications.

    This provides a structured way to document observation data types with
    comprehensive metadata that helps developers understand the expected
    format, constraints, and usage of each data type.
    """

    description: str
    shape: str = ""
    units: str = ""
    source: str = ""
    constraints: str = ""
    example: str = ""


# Core robot and sensor data types
Pose2D = Annotated[
    np.ndarray,
    DataSpec(
        description="Pose 2D in world coordinates",
        shape="(3,)",
        units="meters, meters, radians",
        source="odometry or SLAM",
        constraints="theta ∈ [-π, π]",
        example="[2.5, 1.2, 0.785]",
    ),
]

Pose3D = Annotated[
    np.ndarray,
    DataSpec(
        description="Pose 3D in world coordinates (translation + orientation)",
        shape="(7,)",
        units="meters, meters, meters, quaternion x, quaternion y, quaternion z, quaternion w",
        source="TF tree lookup (tf2_ros)",
        constraints="quaternion must be normalized (x² + y² + z² + w² = 1)",
        example="[1.0, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0]",
    ),
]

RelativePose3D = Annotated[
    np.ndarray,
    DataSpec(
        description="3D goal pose relative to reference frame (e.g., end-effector)",
        shape="(7,)",
        units="meters, meters, meters, quaternion x, quaternion y, quaternion z, quaternion w",
        source="quaternion represents relative rotation delta",
        constraints="quaternion must be normalized (x² + y² + z² + w² = 1)",
        example="[1.0, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0]",
    ),
]

LidarRanges = Annotated[
    np.ndarray,
    DataSpec(
        description="Preprocessed laser scan ranges",
        shape="(n,)",
        units="meters",
        source="lidar sensor",
        constraints="ranges ∈ [0, max_range], NaN replaced with max_range",
        example="[0.5, 1.2, 3.4, ..., 2.1]",
    ),
]

RobotRelativePosition = Annotated[
    np.ndarray,
    DataSpec(
        description="Position relative to robot's local frame",
        shape="(2,)",
        units="meters",
        constraints="x: forward/backward, y: left/right from robot perspective",
        example="[1.5, -0.8]",
    ),
]

# Navigation and planning data types
GoalLocation = Annotated[
    np.ndarray,
    DataSpec(
        description="Goal or waypoint position in world coordinates",
        shape="(3,)",
        units="meters, meters, radians",
        source="navigation planner",
        constraints="theta ∈ [-π, π]",
        example="[5.0, 3.2, 1.57]",
    ),
]

SubgoalLocation = Annotated[
    np.ndarray,
    DataSpec(
        description="Subgoal or intermediate waypoint position in world coordinates",
        shape="(3,)",
        units="meters, meters, radians",
        source="navigation planner",
        constraints="theta ∈ [-π, π]",
        example="[3.0, 2.1, 0.78]",
    ),
]

RobotVelocity = Annotated[
    np.ndarray,
    DataSpec(
        description="Robot velocity command in base frame",
        shape="(3,)",
        units="meters/second, meters/second, radians/second",
        source="robot controller or action",
        constraints="linear.x, linear.y, angular.z",
        example="[0.5, 0.0, 0.2]",
    ),
]

NavigationPath = Annotated[
    np.ndarray,
    DataSpec(
        description="Planned path waypoints in world coordinates",
        shape="(N, 2)",
        units="meters",
        source="navigation planner",
        constraints="N = number of waypoints, x,y coordinates",
        example="[[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]",
    ),
]

ImageData = Annotated[
    np.ndarray,
    DataSpec(
        description="Preprocessed image data from camera sensor",
        shape="(C, H, W) or (H, W)",
        units="normalized or raw pixel values",
        source="camera sensor",
        constraints="CHW format for multi-channel, HW for single channel",
        example="CHW: (3, 480, 640) or HW: (480, 640)",
    ),
]

DistanceAngleMetrics = Annotated[
    np.ndarray,
    DataSpec(
        description="Distance and angle measurements to target",
        shape="(2,)",
        units="meters, radians",
        constraints="distance ≥ 0, angle ∈ [-π, π]",
        example="[2.5, 0.785]",
    ),
]

SafetyStatus = Annotated[
    bool,
    DataSpec(
        description="Safety check result for collision avoidance",
        constraints="True if within safety distance, False otherwise",
        source="laser scan collision detection",
        example="False",
    ),
]

IsTerminal = Annotated[
    bool,
    DataSpec(
        description="Flag indicating if the episode has ended",
        constraints="True if episode is done, False otherwise",
        source="environment termination conditions",
        example="False",
    ),
]

IsFirst = Annotated[
    bool,
    DataSpec(
        description="Flag indicating if this is the first step of an episode",
        constraints="True on the first step after reset, False otherwise",
        source="environment reset/step bookkeeping",
        example="True",
    ),
]

# Pedestrian detection and tracking data types
PedestrianDetections = Annotated[
    people_msgs.People,
    DataSpec(
        description="Detected pedestrians with poses and velocities",
        source="people detector/tracker",
        constraints="Global coordinate frame",
        example="People(people=[Person(position=Point(x=1.0, y=2.0), velocity=Vector3(x=0.5, y=0.0))])",
    ),
]

ArenaPedestrianDetections = Annotated[
    arena_people_msgs.PedestrianFrame,
    DataSpec(
        description="Arena pedestrians with full state information (pose, twist, animation state)",
        source="Arena pedestrian simulator/tracker",
        constraints="Global coordinate frame with header",
        example="PedestrianFrame(header=..., id=[1], name=['ped_1'], position=[1.0, 2.0, 0.0], linear=[0.5, 0.0, 0.0], animation_state=[1])",
    ),
]

PedestrianWorldLocations = Annotated[
    np.ndarray,
    DataSpec(
        description="Pedestrian positions in world/global coordinates",
        shape="(N, 2)",
        units="meters",
        constraints="N = number of pedestrians, x,y coordinates",
        example="[[1.5, 2.3], [4.1, -1.2], [0.8, 3.7]]",
    ),
]

PedestrianRelativeLocations = Annotated[
    np.ndarray,
    DataSpec(
        description="Pedestrian positions relative to robot's local frame",
        shape="(N, 2)",
        units="meters",
        constraints="N = number of pedestrians, x: forward/back, y: left/right from robot",
        example="[[1.5, -0.8], [2.1, 1.3], [-0.5, 2.0]]",
    ),
]

PedestrianRelativeVelocities = Annotated[
    np.ndarray,
    DataSpec(
        description="Velocity vectors in robot's reference frame",
        shape="(N, 2)",
        units="meters/second",
        constraints="N = number of pedestrians, x: forward/back, y: left/right",
        example="[[0.5, 0.2], [-0.3, 0.8]]",
    ),
]

# Pedestrian analysis and social navigation data types
PedestrianTypeMinDistances = Annotated[
    dict[str | int, float],
    DataSpec(
        description="Minimum distances to pedestrians grouped by type/group ID",
        units="meters",
        constraints="Keys are group IDs, values are minimum distances ≥ 0",
        example="{1: 2.5, 2: 4.1, 3: 1.8}",
    ),
]

PedestrianDistances = Annotated[
    dict[str | int, float],
    DataSpec(
        description="Minimum distances to pedestrians keyed by pedestrian ID",
        units="meters",
        constraints="Keys are pedestrian IDs, values are minimum distances ≥ 0",
        example="{101: 2.5, 102: 4.1, 103: 1.8}",
    ),
]

PedestrianTypeArray = Annotated[
    np.ndarray,
    DataSpec(
        description="Array of pedestrian group IDs/types, ordered by detection",
        shape="(N,)",
        constraints="N = number of pedestrians, values are integer group IDs",
        example="[1, 2, 1, 3, 2]",
    ),
]

PedestrianSocialStates = Annotated[
    np.ndarray,
    DataSpec(
        description="Array of pedestrian social/behavior states",
        shape="(N,)",
        constraints="N = number of pedestrians, values are integer behavior codes",
        example="[0, 1, 0, 2, 1]",
    ),
]

ArenaPedestrianStates = Annotated[
    np.ndarray,
    DataSpec(
        description="Array of Arena pedestrian animation/behavior states as uint8 codes",
        shape="(N,)",
        constraints="N = number of pedestrians, values are uint8 state codes",
        example="[1, 0, 2, 1, 3]",
    ),
]

CrowdTimeToContact = Annotated[
    np.ndarray,
    DataSpec(
        description="Constant-velocity time to contact with the pedestrians around the robot",
        shape="(4,)",
        units="seconds, seconds, count, seconds",
        source="pedestrian relative states and the measured robot velocity",
        constraints="[minimum, second minimum, count under 3 s, minimum ahead], times capped at the horizon",
        example="[2.1, 4.8, 1.0, 2.1]",
    ),
]

CrowdReachability = Annotated[
    np.ndarray,
    DataSpec(
        description="Share of the robot's candidate velocities that lead to contact with the pedestrians within the horizon",
        shape="(4,)",
        units="fraction, fraction, count, fraction",
        source="pedestrian relative states, the pedestrians' own velocities and the candidate robot velocities",
        constraints="[largest share, second largest share, pedestrians with share above 0.5, share blocked by any pedestrian]",
        example="[0.6, 0.2, 1.0, 0.7]",
    ),
]

PedestrianTubeValues = Annotated[
    np.ndarray,
    DataSpec(
        description="HJ backward-reachable-tube value per pedestrian: clearance the robot's best steering still achieves within the horizon at its rated speed",
        shape="(N,)",
        units="meters",
        source="ReachabilityTube lookup against each pedestrian's position/velocity relative to the robot",
        constraints="value <= 0 means no steering avoids contact within the horizon under the model",
        example="[1.2, -0.3, 0.8]",
    ),
]

CrowdReachabilityTube = Annotated[
    np.ndarray,
    DataSpec(
        description="HJ backward-reachable-tube summary across pedestrians",
        shape="(4,)",
        units="meters, meters, count, meters",
        source="PedestrianTubeValues reduced across the pedestrians in range",
        constraints="[minimum, second minimum, count with value <= 0, minimum ahead], clipped to +/- value_cap",
        example="[-0.2, 0.9, 1.0, -0.2]",
    ),
]

# Additional encoded output types for observation spaces
MotionStateVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Robot motion state representation including velocity magnitude and direction",
        shape="(4,)",
        units="normalized, radians, normalized, normalized",
        constraints="[velocity_magnitude, velocity_direction, consistency_score, stability_metric]",
        example="[0.75, 0.785, 0.92, 0.88]",
    ),
]

KinematicStateVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Complete kinematic state including normalized pose and velocities",
        shape="(7,)",
        units="normalized, normalized, normalized, normalized, normalized, normalized, normalized",
        constraints="[norm_x, norm_y, cos_yaw, sin_yaw, norm_linear_vel, norm_angular_vel, speed_magnitude]",
        example="[0.5, -0.3, 0.707, 0.707, 0.4, 0.1, 0.41]",
    ),
]

TrajectoryStateVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Trajectory state with path smoothness and curvature metrics",
        shape="(8,)",
        units="normalized, normalized, normalized, normalized, normalized, normalized, normalized, normalized",
        constraints="[norm_x, norm_y, cos_yaw, sin_yaw, norm_linear_vel, norm_angular_vel, "
        "path_smoothness, path_curvature]",
        example="[0.5, -0.3, 0.707, 0.707, 0.4, 0.1, 0.85, 0.62]",
    ),
]

RobotActionVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Robot action command vector (last executed action)",
        shape="(2,) or (3,)",
        units="meters/second, radians/second",
        constraints="2D: [linear_vel, angular_vel], 3D: [linear_vel, translational_vel, angular_vel]",
        example="[0.5, 0.2] or [0.5, 0.1, 0.2]",
    ),
]

GoalRelativePosition = Annotated[
    np.ndarray,
    DataSpec(
        description="Goal position in robot's local coordinate frame",
        shape="(2,)",
        units="meters",
        constraints="x: forward/backward, y: left/right from robot perspective",
        example="[2.0, -1.5]",
    ),
]

SubgoalRelativePosition = Annotated[
    np.ndarray,
    DataSpec(
        description="Subgoal position in robot's local coordinate frame",
        shape="(2,)",
        units="meters",
        constraints="x: forward/backward, y: left/right from robot perspective",
        example="[2.0, -1.5]",
    ),
]

EnvironmentContextVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Environment analysis with obstacle density per sector and safety metrics",
        shape="(num_sectors + 3,)",
        units="normalized density values and metrics",
        constraints="[sector_densities..., total_density, min_clearance, obstacle_count]",
        example="[0.2, 0.8, 0.1, 0.0, 0.4, 0.35, 1.5, 12.0]",
    ),
]

SpatialAwarenessVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Spatial awareness with directional clearances and corridor detection",
        shape="(num_directions + 2,)",
        units="meters and boolean",
        constraints="[directional_clearances..., corridor_detected, corridor_direction]",
        example="[2.5, 1.8, 0.5, 3.2, 1.0, 0.785]",
    ),
]

ObstacleProximityVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Obstacle proximity analysis with zone occupancy and emergency indicators",
        shape="(num_zones + 2,)",
        units="normalized occupancy and boolean flags",
        constraints="[zone_occupancies..., emergency_stop_needed, has_valid_readings]",
        example="[0.2, 0.8, 0.0, 0.1, 0.0, 1.0]",
    ),
]

# Feature map output types for environment spaces
PedestrianFeatureMap = Annotated[
    np.ndarray,
    DataSpec(
        description="2D feature map representing pedestrian positions and velocities",
        shape="(map_size, map_size)",
        units="normalized density or velocity values",
        constraints="Grid-based representation with robot at center",
        example="64x64 grid with pedestrian velocity magnitudes",
    ),
]

LaserFeatureMap = Annotated[
    np.ndarray,
    DataSpec(
        description="Stacked laser scan feature maps for temporal analysis",
        shape="(map_size, map_size)",
        units="normalized range values",
        constraints="Multi-frame aggregation of laser data in grid format",
        example="32x32 grid showing obstacle history",
    ),
]

SemanticFeatureMap = Annotated[
    np.ndarray,
    DataSpec(
        description="Semantic feature map with classified environmental elements",
        shape="(map_size, map_size)",
        units="classification values or binary occupancy",
        constraints="Grid representation with semantic labels",
        example="Feature map with pedestrian types or social states",
    ),
]

SocialStateFeatureMap = Annotated[
    np.ndarray,
    DataSpec(
        description="Feature map encoding pedestrian social states in spatial grid",
        shape="(map_size, map_size)",
        units="integer social state codes",
        constraints="Grid with state codes for pedestrians, 0 elsewhere",
        example="32x32 grid with sparse integer values representing social behaviors",
    ),
]

PedestrianTypeFeatureMap = Annotated[
    np.ndarray,
    DataSpec(
        description="Feature map encoding pedestrian types in spatial grid",
        shape="(map_size, map_size)",
        units="integer type codes",
        constraints="Grid with type codes for pedestrians, -1 for empty cells",
        example="32x32 grid with sparse integer values representing pedestrian types",
    ),
]

# Localization output types
FilteredOdometryVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Filtered and normalized odometry data with optional acceleration",
        shape="(2,) or (4,)",
        units="normalized velocity and acceleration",
        constraints="[linear_vel, angular_vel] or [linear_vel, angular_vel, linear_acc, angular_acc]",
        example="[0.5, 0.2] or [0.5, 0.2, 0.1, 0.05]",
    ),
]

StabilizedPoseVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Stabilized pose representation with trigonometric orientation encoding",
        shape="(4,) or (5,)",
        units="normalized position and unitless trigonometric components",
        constraints="[norm_x, norm_y, cos_yaw, sin_yaw, confidence?] with optional confidence metric",
        example="[0.5, 0.2, 0.707, 0.707] or [0.5, 0.2, 0.707, 0.707, 0.9]",
    ),
]

CombinedLocalizationVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Combined localization vector integrating pose and velocity information",
        shape="(6,)",
        units="normalized position, trigonometric orientation, and normalized velocities",
        constraints="[norm_x, norm_y, cos_yaw, sin_yaw, norm_linear_vel, norm_angular_vel]",
        example="[0.5, 0.2, 0.707, 0.707, 0.3, 0.1]",
    ),
]

MissionContextVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Mission context information with progress tracking and temporal awareness",
        shape="(4,)",
        units="normalized progress, time, phase, and urgency metrics",
        constraints="[progress, time_normalized, mission_phase, urgency] all ∈ [0,1]",
        example="[0.6, 0.3, 0.8, 0.2]",
    ),
]

PerformanceContextVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Performance metrics including efficiency and smoothness analysis",
        shape="(4,)",
        units="normalized efficiency and performance metrics",
        constraints="[path_efficiency, energy_efficiency, smoothness, overall_performance] all ∈ [0,1]",
        example="[0.85, 0.7, 0.9, 0.82]",
    ),
]

SafetyContextVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Safety context with risk assessment and collision monitoring",
        shape="(4,)",
        units="normalized risk and safety metrics",
        constraints="[current_risk, avg_risk, violation_rate, safety_margin] all ∈ [0,1]",
        example="[0.2, 0.15, 0.05, 0.85]",
    ),
]

RobotPoseVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Normalized robot pose in world coordinates",
        shape="(3,)",
        units="normalized position and orientation",
        constraints="[norm_x, norm_y, normalized_theta] with theta ∈ [-1,1]",
        example="[0.5, -0.3, 0.25]",
    ),
]

LocalizationQualityVector = Annotated[
    np.ndarray,
    DataSpec(
        description="Localization quality assessment with pose uncertainty and consistency metrics",
        shape="(6,)",
        units="normalized metrics",
        constraints="[pose_uncertainty, velocity_consistency, position_drift, angular_drift, "
        "filter_confidence, measurement_quality]",
        example="[0.1, 0.95, 0.02, 0.01, 0.98, 0.88]",
    ),
]

JointStates = Annotated[
    dict[str, dict[str, float]],
    DataSpec(
        description="Dictionary mapping joint names to their current kinematic states (position, velocity, effort)",
        source="/joint_states topic (sensor_msgs/JointState)",
        units="position: rad, velocity: rad/s, effort: N·m",
        constraints="keys: joint names (str), values: {'position': rad, 'velocity': rad/s, 'effort': N·m}",
        example=(
            "{"
            "'shoulder_pan_joint': {'position': 0.0, 'velocity': 0.01, 'effort': 1.2}, "
            "'elbow_joint': {'position': 1.57, 'velocity': 0.0, 'effort': 0.5}"
            "}"
        ),
    ),
]

ArmActionTrajectory = Annotated[
    tuple[np.ndarray, float],
    DataSpec(
        description="Tuple storing a arm joint Trajectory (action_array, time_from_start)",
        source="/last_arm_action topic (trajectory_msgs/JointTrajectory)",
        units="action_array: rad, time_from_start: seconds",
        example=("([1.57, 0.0, 1.32, 1.2, 1.1, 0.0], 0.1)"),
    ),
]

GripperState = Annotated[
    dict[str, float | bool],
    DataSpec(
        description="Gripper state from action feedback",
        source="gripper action feedback topic (_action/feedback)",
        units="position: meters, effort: Newtons",
        constraints="keys: position, effort, stalled, reached_goal",
        example="{'position': 0.085, 'effort': 5.0, 'stalled': False, 'reached_goal': True}",
    ),
]


@dataclass(frozen=True)
class ContactPoint:
    """One contact point reported by contact sensor."""

    other: str
    position: np.ndarray
    normal: np.ndarray
    depth: float
    wrench: np.ndarray | None = None


@dataclass(frozen=True)
class ContactData:
    """All contacts reported by a contact sensor."""

    contacts: tuple[ContactPoint, ...] = ()

    @property
    def in_contact(self) -> bool:
        return bool(self.contacts)


ContactDataSpec = Annotated[
    ContactData,
    DataSpec(
        description="Contact state of one contact sensor.",
        source="Gazebo contact sensor bridged as ros_gz_interfaces/msg/Contacts",
        units="position: m (x,y,z), normal: unitless (x,y,z), depth: m, wrench: N | Nm (Fx,Fy,Fz,Tx,Ty,Tz)",
        constraints="empty tuple means no contact",
        example=(
            "ContactData(contacts=("
            "ContactPoint("
            "other='target_box::box_link', "
            "position=array([0.45, 0.12, 0.05]), "
            "normal=array([0.0, -1.0, 0.0]), "
            "depth=0.003, "
            "wrench=array([12.5, 0.2, -1.1, 0.0, 0.0, 0.0])"
            "),)"
            ")"
        ),
    ),
]


@dataclass(frozen=True)
class GraspState:
    other: tuple[str, ...] = ()

    @property
    def grasping(self) -> bool:
        return bool(self.other)


GraspStateSpec = Annotated[
    GraspState,
    DataSpec(
        description="Grasp state of a Gripper.",
        shape="tuple of model names",
        source="Contact data.",
        constraints="empty tuple means nothing is grasped",
        example="GraspState(other=('target_cube',))",
    ),
]


def is_untracked_pose(pose: Pose3D) -> bool:
    """True for the zero pose a TF pose generator holds before its frame exists."""
    return bool(np.linalg.norm(pose[:3]) < 1e-6)

@dataclass(frozen=True)
class PhaseObjectState:
    key: str
    name: str
    link: str = ""
    frame: str = ""


@dataclass(frozen=True)
class TaskPhaseState:
    episode: str | None = None
    phase: int | None = None
    kind: str | None = None
    objects: tuple[PhaseObjectState, ...] = ()

TaskPhaseStateSpec = Annotated[
    TaskPhaseState,
    DataSpec(
        description="Active task phase and the objects it addresses",
        shape="scalar dataclass; objects is a tuple of PhaseObjectState",
        source="arena_runtime_msgs/TaskPhase collected from <robot_ns>/task_phase",
        constraints="phase is -1 when no phase is active; objects preserves producer order and keys",
        example=(
            "TaskPhaseState("
            "episode='7', phase=0, kind='grasp', "
            "objects=(PhaseObjectState(key='object', name='target_cube', "
            "frame='env_0/target_cube'),))"
        ),
    ),
]

@dataclass(frozen=True)
class ManipulationTarget:
    """The object addressed by the robot's active task phase.

    All fields are None when the active phase has no manipulation target.
    A usable target has both ``target_object_name`` and ``target_object_pose``;
    the pose is None while its TF frame is not available yet.
    """

    target_object_name: str | None = None
    target_object_pose: Pose3D | None = None

    # Optional context
    target_object_frame: str | None = None
    target_object_link: str | None = None
    target_object_key: str | None = None
    episode: str | None = None
    phase: int | None = None
    phase_kind: str | None = None

    @property
    def has_target(self) -> bool:
        """Whether both the target identity and its live pose are available."""
        return (
            self.target_object_name is not None
            and self.target_object_pose is not None
        )


ManipulationTargetSpec = Annotated[
    ManipulationTarget,
    DataSpec(
        description="Object addressed by the robot's active task phase, with live pose in the map frame",
        shape="scalar dataclass; target_object_pose shape (7,)",
        units="pose: m, m, m, quaternion x, quaternion y, quaternion z, quaternion w",
        source="<robot_ns>/task_phase plus TF map -> PhaseObject.frame",
        constraints="all target fields None when no target exists; target_object_pose None while TF is unresolved",
        example=(
            "ManipulationTarget("
            "target_object_name='target_cube', "
            "target_object_pose=array([1.0, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0], dtype=float32), "
            "target_object_frame='env_0/target_cube', "
            "target_object_key='object', episode='7', phase=0, phase_kind='grasp')"
        ),
    ),
]


# Export all type annotations for easy importing
__all__ = [
    "DataSpec",
    "Pose2D",
    "Pose3D",
    "is_untracked_pose",
    "RelativePose3D",
    "LidarRanges",
    "RobotRelativePosition",
    "GoalLocation",
    "SubgoalLocation",
    "RobotVelocity",
    "NavigationPath",
    "ImageData",
    "DistanceAngleMetrics",
    "SafetyStatus",
    "IsTerminal",
    "PedestrianDetections",
    "ArenaPedestrianDetections",
    "PedestrianWorldLocations",
    "PedestrianRelativeLocations",
    "PedestrianRelativeVelocities",
    "PedestrianTypeMinDistances",
    "PedestrianTypeArray",
    "PedestrianSocialStates",
    "CrowdTimeToContact",
    "CrowdReachability",
    "PedestrianTubeValues",
    "CrowdReachabilityTube",
    "MotionStateVector",
    "KinematicStateVector",
    "TrajectoryStateVector",
    "RobotActionVector",
    "SubgoalRelativePosition",
    "EnvironmentContextVector",
    "SpatialAwarenessVector",
    "ObstacleProximityVector",
    "PedestrianFeatureMap",
    "LaserFeatureMap",
    "SemanticFeatureMap",
    "SocialStateFeatureMap",
    "PedestrianTypeFeatureMap",
    "FilteredOdometryVector",
    "StabilizedPoseVector",
    "CombinedLocalizationVector",
    "MissionContextVector",
    "PerformanceContextVector",
    "SafetyContextVector",
    "RobotPoseVector",
    "LocalizationQualityVector",
    "JointStates",
    "ArmActionTrajectory",
    "GripperState",
    "ContactPoint",
    "ContactData",
    "ContactDataSpec",
    "GraspState",
    "GraspStateSpec",
    "PhaseObjectState",
    "TaskPhaseState",
    "ManipulationTarget",
    "ManipulationTargetSpec",
]
