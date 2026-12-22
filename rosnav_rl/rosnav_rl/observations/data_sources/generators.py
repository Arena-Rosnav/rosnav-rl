"""
This module contains all Generator classes.

Generators are data sources that produce new, derived data by performing
calculations on data from other `DataSource`s.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast
from warnings import warn

import arena_people_msgs.msg as arena_people_msgs
import numpy as np
import people_msgs.msg as people_msgs
import rclpy
import rclpy.duration
import rclpy.time
import tf2_ros
from arena_runtime_msgs.msg import PhaseObject, TaskPhase
from scipy.spatial.transform import Rotation as R
from tf_transformations import euler_from_quaternion

if TYPE_CHECKING:
    from rosnav_rl.cfg.parameters import AgentParameters
from ..utils.pose import Pose2DType
from ..utils.reachability_tube import ReachabilityTube
from ..utils.semantic import (
    candidate_velocities,
    get_relative_pos_to_robot,
    get_relative_vel_to_robot,
    reachability_scalars,
    straight_line_subgoal,
    time_to_contact,
)
from ..utils.types import (
    ArenaPedestrianDetections,
    ArenaPedestrianStates,
    ContactData,
    ContactDataSpec,
    ContactPoint,
    CrowdReachability,
    CrowdReachabilityTube,
    CrowdTimeToContact,
    DistanceAngleMetrics,
    GoalLocation,
    GraspState,
    LidarRanges,
    ManipulationTarget,
    ManipulationTargetSpec,
    PedestrianDetections,
    PedestrianDistances,
    PedestrianRelativeLocations,
    PedestrianRelativeVelocities,
    PedestrianSocialStates,
    PedestrianTubeValues,
    PedestrianTypeArray,
    PedestrianTypeMinDistances,
    PedestrianWorldLocations,
    PhaseObjectState,
    Pose2D,
    Pose3D,
    RelativePose3D,
    RobotRelativePosition,
    RobotVelocity,
    SafetyStatus,
    SubgoalLocation,
    TaskPhaseState,
    TaskPhaseStateSpec,
    is_untracked_pose,
)
from .base import Generator


class RobotPoseTFGenerator(Generator[Pose2D]):
    """Robot 2D Pose Generator (TF-based)

    Generates the robot's 2D pose (x, y, theta) by listening to the TF tree.
    Looks up the transform from source_frame to target_frame.

    Output Format: np.ndarray of shape (3,) [x, y, theta]
    """

    # This generator doesn't depend on other data sources - it gets data from TF
    requires = {}

    def __init__(
        self,
        name: str,
        node: rclpy.Node | None = None,
        source_frame: str = "",
        target_frame: str = "map",
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        if not node:
            raise ValueError("RobotPoseTFGenerator requires a ROS 2 node.")
        if not source_frame:
            raise ValueError("RobotPoseTFGenerator requires a non-empty source_frame.")

        self._node = node

        self._tf_buffer = tf2_ros.Buffer(node=self._node)
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self._node)
        self._last_pose = np.array((0.0, 0.0, 0.0), dtype=Pose2DType)
        self._is_initialized = False

        self.SOURCE_FRAME: str = source_frame
        self.TARGET_FRAME: str = target_frame

    def _generate(self, simulation_state_container: AgentParameters, **kwargs: Any) -> Pose2D:
        """Generates the robot's 2D pose (x, y, theta) from the TF tree.

        Args:
            simulation_state_container (AgentParameters): Simulation state for context
            **kwargs: Additional keyword arguments (unused)

        Returns:
            Pose2D: Robot pose as np.ndarray of shape (3,) [x, y, theta] in target frame

        Example:
            [1.2, 3.4, 0.78]
        """

        if not self._is_initialized:
            try:
                available = self._tf_buffer.can_transform(
                    self.TARGET_FRAME,
                    self.SOURCE_FRAME,
                    rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=1.0),
                )
                if not available:
                    self._node.get_logger().warn(
                        f"Waiting for transform from '{self.SOURCE_FRAME}' to"
                        f" '{self.TARGET_FRAME}': frame not yet available"
                    )
                    return self._last_pose
                self._is_initialized = True
            except (
                tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException,
            ) as e:
                self._node.get_logger().warn(
                    f"Waiting for transform from '{self.SOURCE_FRAME}' to '{self.TARGET_FRAME}': {e}"
                )
                return self._last_pose

        try:
            transform_stamped = self._tf_buffer.lookup_transform(
                self.TARGET_FRAME,
                self.SOURCE_FRAME,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1),
            )
            trans = transform_stamped.transform.translation
            rot = transform_stamped.transform.rotation
            _, _, theta = euler_from_quaternion([rot.x, rot.y, rot.z, rot.w])
            self._last_pose = np.array((trans.x, trans.y, theta), dtype=Pose2DType)
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as e:
            self._node.get_logger().warn(
                f"Could not get transform from '{self.SOURCE_FRAME}' to '{self.TARGET_FRAME}': {e}"
            )
        return self._last_pose


class GoalLocationInRobotFrameGenerator(Generator[RobotRelativePosition]):
    """Goal Location in Robot Frame Generator

    Transforms the global goal position into the robot's local coordinate frame for relative navigation planning.

    Technical Specifications:
    - Input: Global goal pose, robot pose
    - Output: Goal position in robot-centric frame

    Output Format: np.ndarray of shape (2,) [x, y] in robot frame

    Applications: Goal-directed navigation, local planning.
    """

    # Schema-based requirements with rich metadata (inspired by Albumentations)
    requires = {
        "robot_pose": Pose2D,
        "goal_pose": GoalLocation,
    }

    def _generate(
        self,
        robot_pose: Pose2D,
        goal_pose: GoalLocation,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> RobotRelativePosition:
        """Transforms the global goal position into the robot's local coordinate frame.

        Args:
            robot_pose (Pose2D): Robot pose in map frame [x, y, theta]
            goal_pose (GoalLocation): Goal pose in map frame [x, y]
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            RobotRelativePosition: Goal position in robot frame as np.ndarray (2,)

        Example:
            [2.5, -1.0]
        """
        return get_relative_pos_to_robot(robot_pose, np.array([[goal_pose["x"], goal_pose["y"], 1]])).squeeze(0)


class StraightLineSubgoalGenerator(Generator[SubgoalLocation]):
    """Subgoal on the robot-to-goal line, looking ahead in proportion to the last commanded speed."""

    requires = {
        "robot_pose": Pose2D,
        "goal_pose": GoalLocation,
        "last_action": RobotVelocity,
    }

    def __init__(
        self,
        name: str,
        min_lookahead_dist: float = 0.5,
        max_lookahead_dist: float = 2.5,
        lookahead_time: float = 1.5,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self._min_lookahead = min_lookahead_dist
        self._max_lookahead = max_lookahead_dist
        self._lookahead_time = lookahead_time

    def _generate(
        self,
        robot_pose: Pose2D,
        goal_pose: GoalLocation,
        last_action: RobotVelocity,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> SubgoalLocation:
        x, y = straight_line_subgoal(
            (float(robot_pose["x"]), float(robot_pose["y"])),
            (float(goal_pose["x"]), float(goal_pose["y"])),
            math.hypot(float(last_action[0]), float(last_action[1])),
            self._min_lookahead,
            self._max_lookahead,
            self._lookahead_time,
        )
        return np.array((x, y, 0.0), dtype=Pose2DType)


class SubgoalLocationInRobotFrameGenerator(Generator[RobotRelativePosition]):
    """Subgoal Location in Robot Frame Generator

    Transforms subgoal location from global coordinates to robot's reference frame.
    Provides navigation-relevant subgoal position relative to the current robot pose.

    Technical Specifications:
    - Input: Global subgoal pose, robot pose
    - Output: Subgoal position in robot-centric frame

    Output Format: np.ndarray of shape (2,) [x, y] in robot frame

    Applications: Waypoint navigation, hierarchical planning.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "subgoal_pose": SubgoalLocation,
        "robot_pose": Pose2D,
    }

    def _generate(
        self,
        subgoal_pose: SubgoalLocation,
        robot_pose: Pose2D,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> RobotRelativePosition:
        """Transforms the global subgoal position into the robot's local coordinate frame.

        Args:
            subgoal_pose (SubgoalLocation): Subgoal pose in map frame [x, y]
            robot_pose (Pose2D): Robot pose in map frame [x, y, theta]
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            RobotRelativePosition: Subgoal position in robot frame as np.ndarray (2,)

        Example:
            [1.0, 3.2]
        """
        return get_relative_pos_to_robot(robot_pose, np.array([[subgoal_pose["x"], subgoal_pose["y"], 1]])).squeeze(0)


class DistAngleToGoalGenerator(Generator[DistanceAngleMetrics]):
    """Distance and Angle to Goal Generator

    Computes the distance and angle to the goal from the robot's perspective.
    Provides navigation-relevant metrics for goal-directed behavior.

    Technical Specifications:
    - Input: Goal position in robot frame
    - Output: Distance and angle to goal

    Output Format: np.ndarray of shape (2,) [distance, angle]

    Applications: Reward shaping, navigation heuristics.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "goal_in_robot_frame": RobotRelativePosition,
    }

    def _generate(
        self,
        goal_in_robot_frame: RobotRelativePosition,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> DistanceAngleMetrics:
        """Computes the distance and angle to the goal from the robot's perspective.

        Args:
            goal_in_robot_frame (RobotRelativePosition): Goal position in robot frame [x, y]
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            DistanceAngleMetrics: np.ndarray (2,) [distance, angle]

        Example:
            [3.5, 0.78]
        """
        dist_to_goal = np.linalg.norm(goal_in_robot_frame)
        angle_to_goal = np.arctan2(goal_in_robot_frame[1], goal_in_robot_frame[0])
        return np.array((dist_to_goal, angle_to_goal))


class DistAngleToSubgoalGenerator(Generator[DistanceAngleMetrics]):
    """Distance and Angle to Subgoal Generator

    Computes the distance and angle to the subgoal from the robot's perspective.
    Similar to goal metrics but for intermediate waypoints.

    Technical Specifications:
    - Input: Subgoal position in robot frame
    - Output: Distance and angle to subgoal

    Output Format: np.ndarray of shape (2,) [distance, angle]

    Applications: Hierarchical navigation, subgoal-based planning.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "subgoal_in_robot_frame": RobotRelativePosition,
    }

    def _generate(
        self,
        subgoal_in_robot_frame: RobotRelativePosition,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> DistanceAngleMetrics:
        """Computes the distance and angle to the subgoal from the robot's perspective.

        Args:
            subgoal_in_robot_frame (RobotRelativePosition): Subgoal position in robot frame [x, y]
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            DistanceAngleMetrics: np.ndarray (2,) [distance, angle]

        Example:
            [2.1, -0.5]
        """
        dist_to_goal = np.linalg.norm(subgoal_in_robot_frame)
        angle_to_goal = np.arctan2(subgoal_in_robot_frame[1], subgoal_in_robot_frame[0])
        return np.array((dist_to_goal, angle_to_goal))


class LaserSafeDistanceGenerator(Generator[SafetyStatus]):
    """Laser Safe Distance Generator

    Computes the minimum safe distance from laser scan data.
    Provides distance-to-collision information for navigation safety.

    Technical Specifications:
    - Input: Laser scan ranges
    - Output: Boolean safety status (True if too close)

    Output Format: bool

    Applications: Collision avoidance, safety monitoring.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "front_laser": LidarRanges,
    }

    def _generate(
        self,
        front_laser: LidarRanges,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> SafetyStatus:
        """Computes the minimum safe distance from front laser scan data.

        Args:
            front_laser (LidarRanges): Laser scan ranges (np.ndarray)
            simulation_state_container (AgentParameters): Provides robot safety distance
            **kwargs: Additional keyword arguments (unused)

        Returns:
            SafetyStatus: True if minimum distance is below safety threshold, else False

        Example:
            True (if too close), False (if safe)
        """
        min_distance = np.min(front_laser) if len(front_laser) > 0 else float("inf")
        safety_distance = simulation_state_container.safety_distance
        return min_distance <= safety_distance


class PedestrianRelativeLocationGenerator(Generator[PedestrianRelativeLocations]):
    """Pedestrian Relative Location Generator (Optimized)

    Generates the relative locations of pedestrians with respect to the robot using pre-allocated buffers and vectorized extraction.

    Technical Specifications:
    - Input: Robot pose, detected pedestrian positions (global)
    - Output: Pedestrian positions in robot-centric frame
    - Buffer reuse for high-frequency efficiency

    Output Format: np.ndarray of shape (N, 2) [x, y] for N pedestrians

    Applications: Social navigation, crowd interaction, feature map encoding.
    """

    requires = {
        "robot_pose": Pose2D,
        "people_data": PedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._pose_buffer = None
        self._result_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        robot_pose: Pose2D,
        people_data: people_msgs.People,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianRelativeLocations:
        """Generates the relative locations of pedestrians with respect to the robot.

        Args:
            robot_pose (Pose2D): Robot pose in map frame [x, y, theta]
            people_data (people_msgs.People): List of detected pedestrians (global positions)
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianRelativeLocations: np.ndarray of shape (N, 2) [x, y] in robot frame for N pedestrians

        Example:
            [[2.1, 1.0], [-1.5, 0.5]]
        """
        if not people_data or not people_data.people:
            return np.array([])

        num_peds = len(people_data.people)
        if self._pose_buffer is None or self._last_num_peds != num_peds:
            self._pose_buffer = np.ones((num_peds, 3), dtype=np.float32)
            self._result_buffer = np.empty((num_peds, 2), dtype=np.float32)
            self._last_num_peds = num_peds

        # positions
        self._pose_buffer[:, :2] = np.array(
            [(p.position.x, p.position.y) for p in people_data.people], dtype=np.float32
        )

        # Use pre-allocated result buffer if get_relative_pos_to_robot supports it
        return get_relative_pos_to_robot(
            robot_pose=robot_pose,
            distant_poses=self._pose_buffer,
            output_buffer=self._result_buffer,
        )


class PedestrianLocationGenerator(Generator[PedestrianWorldLocations]):
    """Pedestrian World Location Generator

    Generates absolute locations of pedestrians in world coordinates.
    Simple extraction of pedestrian positions from detection data.

    Technical Specifications:
    - Input: Detected pedestrian positions (global)
    - Output: Pedestrian positions in world frame
    - Buffer reuse for efficiency

    Output Format: np.ndarray of shape (N, 2) [x, y] for N pedestrians

    Applications: Global crowd analysis, visualization, logging.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "people_data": PedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._locations_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        people_data: people_msgs.People,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianWorldLocations:
        """Generates absolute locations of pedestrians in world coordinates.

        Args:
            people_data (people_msgs.People): List of detected pedestrians (global positions)
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianWorldLocations: np.ndarray of shape (N, 2) [x, y] in world frame for N pedestrians

        Example:
            [[1.0, 2.0], [3.5, -0.5]]
        """
        if not people_data or not people_data.people:
            return np.array([])

        num_peds = len(people_data.people)
        if self._locations_buffer is None or self._last_num_peds != num_peds:
            self._locations_buffer = np.empty((num_peds, 2), dtype=np.float32)
            self._last_num_peds = num_peds

        self._locations_buffer[:, 0] = [p.position.x for p in people_data.people]
        self._locations_buffer[:, 1] = [p.position.y for p in people_data.people]
        return self._locations_buffer[:num_peds]


class PedestrianRelativeVelGenerator(Generator[PedestrianRelativeVelocities]):
    """Pedestrian Relative Velocity Generator

    Generates the full velocity vectors of pedestrians relative to the robot.
    Computes pedestrian velocities in the robot's reference frame for motion prediction and social navigation.

    Technical Specifications:
    - Input: Robot pose, detected pedestrian velocities (global)
    - Output: Pedestrian velocities in robot-centric frame
    - Buffer reuse for efficiency

    Output Format: np.ndarray of shape (N, 2) [vx, vy] for N pedestrians

    Applications: Social navigation, motion prediction, feature map encoding.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "robot_pose": Pose2D,
        "people_data": PedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._vel_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        robot_pose: Pose2D,
        people_data: people_msgs.People,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianRelativeVelocities:
        """Generates the full velocity vectors of pedestrians relative to the robot.

        Args:
            robot_pose (Pose2D): Robot pose in map frame [x, y, theta]
            people_data (people_msgs.People): List of detected pedestrians (global velocities)
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianRelativeVelocities: np.ndarray of shape (N, 2) [vx, vy] in robot frame for N pedestrians

        Example:
            [[0.5, 1.2], [-0.8, 0.3]]
        """
        if not people_data or not people_data.people:
            return np.array([])

        num_peds = len(people_data.people)
        if self._vel_buffer is None or self._last_num_peds != num_peds:
            self._vel_buffer = np.empty((num_peds, 2), dtype=np.float32)
            self._last_num_peds = num_peds

        self._vel_buffer[:, 0] = [p.velocity.x for p in people_data.people]
        self._vel_buffer[:, 1] = [p.velocity.y for p in people_data.people]

        return get_relative_vel_to_robot(
            robot_pose=robot_pose,
            pedestrian_vel_vector=self._vel_buffer[:num_peds],
        )


class PedestrianRelativeVelXGenerator(Generator[PedestrianRelativeVelocities]):
    """Pedestrian Relative Velocity X-Component Generator

    Extracts the X component of pedestrian velocities in the robot's frame.
    Provides the forward/backward velocity component for each pedestrian.

    Technical Specifications:
    - Input: Pedestrian velocities in robot frame
    - Output: X component (forward/backward) for each pedestrian

    Output Format: np.ndarray of shape (N,) for N pedestrians

    Applications: Flow analysis, feature map encoding, crowd movement prediction.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "pedestrian_relative_velocities": PedestrianRelativeVelocities,
    }

    def _generate(
        self,
        pedestrian_relative_velocities: PedestrianRelativeVelocities,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianRelativeVelocities:
        """Extracts the X component of pedestrian velocities in the robot's frame.

        Args:
            pedestrian_relative_velocities (PedestrianRelativeVelocities): np.ndarray (N, 2) of velocities
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianRelativeVelocities: np.ndarray (N,) X component for N pedestrians

        Example:
            [0.5, -0.8]
        """
        if len(pedestrian_relative_velocities) == 0:
            return np.array([])
        return pedestrian_relative_velocities[:, 0]


class PedestrianRelativeVelYGenerator(Generator[PedestrianRelativeVelocities]):
    """Pedestrian Relative Velocity Y-Component Generator

    Generates the y-component of pedestrian velocities relative to the robot.
    Extracts left/right motion component in robot's local y-axis.

    Technical Specifications:
    - Input: Pedestrian velocities in robot frame
    - Output: Y component (left/right) for each pedestrian

    Output Format: np.ndarray of shape (N,) for N pedestrians

    Applications: Lateral flow analysis, feature map encoding, group movement detection.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "pedestrian_relative_velocities": PedestrianRelativeVelocities,
    }

    def _generate(
        self,
        pedestrian_relative_velocities: PedestrianRelativeVelocities,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianRelativeVelocities:
        """Extracts the Y component of pedestrian velocities in the robot's frame.

        Args:
            pedestrian_relative_velocities (PedestrianRelativeVelocities): np.ndarray (N, 2) of velocities
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianRelativeVelocities: np.ndarray (N,) Y component for N pedestrians

        Example:
            [1.2, 0.3]
        """
        return (
            pedestrian_relative_velocities[:, 1]
            if len(pedestrian_relative_velocities) > 0
            else pedestrian_relative_velocities
        )


class PedestrianDistanceGenerator(Generator[PedestrianTypeMinDistances]):
    """Pedestrian Type Minimum Distance Generator

    Calculates the minimum distance to pedestrians of each type/group.
    Uses pedestrian relative locations and group IDs to compute the minimum distance to each unique type.

    Technical Specifications:
    - Input: Pedestrian relative locations, group IDs
    - Output: Dictionary mapping group ID to minimum distance

    Output Format: dict {group_id: min_distance}

    Applications: Social group analysis, safety metrics, reward shaping.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "pedestrian_relative_locations": PedestrianRelativeLocations,  # Output from PedestrianRelativeLocationGenerator
        "people_data": PedestrianDetections,
    }

    def _generate(
        self,
        pedestrian_relative_locations: PedestrianRelativeLocations,
        people_data: people_msgs.People,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianTypeMinDistances:
        """Calculates the minimum distance to pedestrians of each type/group.

        Args:
            pedestrian_relative_locations (PedestrianRelativeLocations): np.ndarray (N, 2) of positions in robot frame
            people_data (people_msgs.People): List of detected pedestrians (tags for group_id)
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianTypeMinDistances: dict {group_id: min_distance}

        Example:
            {"1": 2.3, "2": 1.1}
        """
        if len(pedestrian_relative_locations) == 0 or not people_data.people:
            return {}

        if len(pedestrian_relative_locations) != len(people_data.people):
            warn("Number of pedestrian locations and people do not match!", stacklevel=2)
            return {}

        # Vectorized distance calculation for efficiency
        distances = np.linalg.norm(pedestrian_relative_locations, axis=1)
        min_distances = defaultdict(lambda: float("inf"))

        for i, person in enumerate(people_data.people):
            try:
                group_id = person.tags[person.tagnames.index("group_id")]
                distance = distances[i]

                if distance < min_distances[group_id]:
                    min_distances[group_id] = distance
            except (ValueError, IndexError):
                # Skip person if 'group_id' tag is missing or malformed
                continue

        return dict(min_distances)


class PedestrianTypeGenerator(Generator[PedestrianTypeArray]):
    """Pedestrian Type Array Generator

    Generates an array of pedestrian group IDs/types (in order).
    Extracts group ID tags from pedestrian data for social navigation.

    Technical Specifications:
    - Input: Detected pedestrian data (tags)
    - Output: Array of group/type IDs for each pedestrian
    - Uses group_id tag as unique identifier

    Output Format: np.ndarray of shape (N,) for N pedestrians

    Applications: Semantic crowd analysis, group-based navigation, feature map encoding.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "people_data": PedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._ped_ids = []
        self._ped_types_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        people_data: people_msgs.People,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianTypeArray:
        """Generates an array of pedestrian group/type IDs (in order).

        Args:
            people_data (people_msgs.People): List of detected pedestrians (tags for group_id)
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianTypeArray: np.ndarray (N,) of group/type IDs for N pedestrians

        Example:
            [1, 2, 1, 3]
        """
        if not people_data or not people_data.people:
            self._ped_ids = []
            self._ped_types_buffer = None
            self._last_num_peds = 0
            return np.array([])

        # Use group_id as the unique identifier for each pedestrian
        try:
            group_id_idx = cast(Sequence[Any], people_data.people)[0].tagnames.index("group_id")
            current_ped_ids = [p.tags[group_id_idx] for p in people_data.people]
        except (ValueError, AttributeError, IndexError):
            warn("Pedestrian group ID not found in the data. Returning empty array.", stacklevel=2)
            self._ped_ids = []
            self._ped_types_buffer = np.array([])
            self._last_num_peds = 0
            return self._ped_types_buffer

        num_peds = len(people_data.people)
        if self._ped_types_buffer is None or self._last_num_peds != num_peds or current_ped_ids != self._ped_ids:
            try:
                self._ped_types_buffer = np.empty(num_peds, dtype=int)
                for i, data in enumerate(people_data.people):
                    self._ped_types_buffer[i] = int(data.tags[group_id_idx])
            except (ValueError, AttributeError, IndexError):
                warn("Pedestrian group ID not found in the data. Returning empty array.", stacklevel=2)
                self._ped_types_buffer = np.array([])
            self._ped_ids = current_ped_ids
            self._last_num_peds = num_peds
        return self._ped_types_buffer[:num_peds] if self._ped_types_buffer is not None else np.array([])


class PedestrianSocialStateGenerator(Generator[PedestrianSocialStates]):
    """Pedestrian Social State Array Generator

    Generates an array of pedestrian social/behavior states (in order).
    Extracts behavior tags from pedestrian data for social-aware navigation.

    Technical Specifications:
    - Input: Detected pedestrian data (tags)
    - Output: Array of social state codes for each pedestrian

    Output Format: np.ndarray of shape (N,) for N pedestrians

    Applications: Social behavior recognition, group interaction modeling, feature map encoding.
    """

    # Schema-based requirements with rich metadata
    requires = {
        "people_data": PedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._ped_ids = []
        self._ped_social_states_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        people_data: people_msgs.People,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianSocialStates:
        """Generates an array of pedestrian social/behavior states (in order).

        Args:
            people_data (people_msgs.People): List of detected pedestrians (tags for behavior)
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianSocialStates: np.ndarray (N,) of social state codes for N pedestrians

        Example:
            [0, 2, 1, 3]
        """
        if not people_data or not people_data.people:
            self._ped_ids = []
            self._ped_social_states_buffer = None
            self._last_num_peds = 0
            return np.array([])

        current_ped_ids = [p.name for p in people_data.people]
        num_peds = len(people_data.people)
        try:
            behavior_idx = cast(Sequence[Any], people_data.people)[0].tagnames.index("behavior")
            self._ped_social_states_buffer = np.empty(num_peds, dtype=int)
            for i, data in enumerate(people_data.people):
                self._ped_social_states_buffer[i] = int(data.tags[behavior_idx])
        except (ValueError, AttributeError, IndexError):
            warn("Pedestrian social state not found in the data. Returning empty array.", stacklevel=2)
            self._ped_social_states_buffer = np.array([])
        self._ped_ids = current_ped_ids
        self._last_num_peds = num_peds
        return self._ped_social_states_buffer[:num_peds] if self._ped_social_states_buffer is not None else np.array([])


# =============================================================================
# ARENA PEDESTRIAN GENERATORS
# =============================================================================
# These generators process arena_people_msgs/PedestrianFrame messages which include
# header, full pose/twist data, and animation states.


def _planar(rows: Sequence[float]) -> np.ndarray:
    """x and y of a flat N x 3 message array."""
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)[:, :2]


class ArenaPedestrianRelativeLocationGenerator(Generator[PedestrianRelativeLocations]):
    """Arena Pedestrian Relative Location Generator

    Generates pedestrian positions relative to the robot's frame using Arena pedestrian data.
    Transforms pedestrian positions from global to robot-centric coordinates.

    Technical Specifications:
    - Input: Robot pose, Arena pedestrian detections (with full pose data)
    - Output: Pedestrian positions in robot-centric frame
    - Handles arena_people_msgs/PedestrianFrame message type

    Output Format: np.ndarray of shape (N, 2) [x, y] for N pedestrians

    Applications: Social navigation with Arena simulator data.
    """

    requires = {
        "robot_pose": Pose2D,
        "arena_people_data": ArenaPedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._pose_buffer = None
        self._result_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        robot_pose: Pose2D,
        arena_people_data: arena_people_msgs.PedestrianFrame,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianRelativeLocations:
        """Generates relative locations of Arena pedestrians with respect to the robot.

        Args:
            robot_pose (Pose2D): Robot pose in map frame [x, y, theta]
            arena_people_data (arena_people_msgs.PedestrianFrame): Arena pedestrian detections
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianRelativeLocations: np.ndarray of shape (N, 2) [x, y] in robot frame
        """
        if not arena_people_data or not arena_people_data.id:
            return np.array([], dtype=np.float32)

        num_peds = len(arena_people_data.id)
        if self._pose_buffer is None or self._last_num_peds != num_peds:
            self._pose_buffer = np.ones((num_peds, 3), dtype=np.float32)
            self._result_buffer = np.empty((num_peds, 2), dtype=np.float32)
            self._last_num_peds = num_peds

        # Extract positions directly into buffer using vectorized operations
        self._pose_buffer[:, :2] = _planar(arena_people_data.position)

        return get_relative_pos_to_robot(
            robot_pose=robot_pose,
            distant_poses=self._pose_buffer,
            output_buffer=self._result_buffer,
        )


class ArenaPedestrianLocationGenerator(Generator[PedestrianWorldLocations]):
    """Arena Pedestrian World Location Generator

    Generates absolute locations of Arena pedestrians in world coordinates.
    Simple extraction of pedestrian positions from Arena detection data.

    Technical Specifications:
    - Input: Arena pedestrian detections (global)
    - Output: Pedestrian positions in world frame

    Output Format: np.ndarray of shape (N, 2) [x, y] for N pedestrians

    Applications: Global crowd analysis with Arena simulator data.
    """

    requires = {
        "arena_people_data": ArenaPedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._location_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        arena_people_data: arena_people_msgs.PedestrianFrame,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianWorldLocations:
        """Generates world locations of Arena pedestrians.

        Args:
            arena_people_data (arena_people_msgs.PedestrianFrame): Arena pedestrian detections
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianWorldLocations: np.ndarray of shape (N, 2) [x, y] in world frame
        """
        if not arena_people_data or not arena_people_data.id:
            return np.array([], dtype=np.float32)

        num_peds = len(arena_people_data.id)
        if self._location_buffer is None or self._last_num_peds != num_peds:
            self._location_buffer = np.empty((num_peds, 2), dtype=np.float32)
            self._last_num_peds = num_peds

        # Direct buffer updates - more cache-friendly
        self._location_buffer[:] = _planar(arena_people_data.position)

        return self._location_buffer


class ArenaPedestrianRelativeVelGenerator(Generator[PedestrianRelativeVelocities]):
    """Arena Pedestrian Relative Velocity Generator

    Generates relative velocities of Arena pedestrians with respect to the robot.
    Transforms pedestrian velocities from global to robot-centric frame.

    Technical Specifications:
    - Input: Robot pose, Arena pedestrian detections (with twist data)
    - Output: Pedestrian velocities in robot-centric frame

    Output Format: np.ndarray of shape (N, 2) [vx, vy] for N pedestrians

    Applications: Motion prediction, collision avoidance with Arena simulator data.
    """

    requires = {
        "robot_pose": Pose2D,
        "arena_people_data": ArenaPedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._vel_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        robot_pose: Pose2D,
        arena_people_data: arena_people_msgs.PedestrianFrame,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianRelativeVelocities:
        """Generates relative velocities of Arena pedestrians.

        Args:
            robot_pose (Pose2D): Robot pose in map frame [x, y, theta]
            arena_people_data (arena_people_msgs.PedestrianFrame): Arena pedestrian detections
            simulation_state_container (AgentParameters): Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianRelativeVelocities: np.ndarray of shape (N, 2) [vx, vy] in robot frame
        """
        if not arena_people_data or not arena_people_data.id:
            return np.array([], dtype=np.float32)

        num_peds = len(arena_people_data.id)
        if self._vel_buffer is None or self._last_num_peds != num_peds:
            self._vel_buffer = np.empty((num_peds, 2), dtype=np.float32)
            self._last_num_peds = num_peds

        # Direct velocity extraction into buffer
        self._vel_buffer[:] = _planar(arena_people_data.linear)

        return get_relative_vel_to_robot(
            robot_pose=robot_pose,
            pedestrian_vel_vector=self._vel_buffer,
        )


class ArenaPedestrianDistanceGenerator(Generator[PedestrianDistances]):
    """Arena Pedestrian Distance Generator

    Computes minimum distances from robot to Arena pedestrians grouped by ID.

    Technical Specifications:
    - Input: Arena pedestrian relative locations
    - Output: Dictionary mapping pedestrian ID to minimum distance

    Output Format: Dict[int, float] {id: distance}

    Applications: Safety monitoring, social distance compliance with Arena data.
    """

    requires = {
        "arena_pedestrian_relative_locations": PedestrianRelativeLocations,
        "arena_people_data": ArenaPedestrianDetections,
    }

    def _generate(
        self,
        arena_pedestrian_relative_locations: PedestrianRelativeLocations,
        arena_people_data: arena_people_msgs.PedestrianFrame,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianDistances:
        """Computes minimum distances to Arena pedestrians by ID.

        Args:
            arena_pedestrian_relative_locations: Relative positions of pedestrians
            arena_people_data: Arena pedestrian detections
            simulation_state_container: Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            PedestrianDistances: Dict mapping pedestrian ID to distance
        """
        if not arena_people_data or not arena_people_data.id or len(arena_pedestrian_relative_locations) == 0:
            return {}

        # Vectorized distance computation (much faster)
        distances_array = np.linalg.norm(arena_pedestrian_relative_locations, axis=1)

        # Build result dict efficiently
        result = {}
        for i, ped_id in enumerate(arena_people_data.id):
            dist = distances_array[i]
            if ped_id not in result or dist < result[ped_id]:
                result[ped_id] = float(dist)

        return result


class ArenaPedestrianStateGenerator(Generator[ArenaPedestrianStates]):
    """Arena Pedestrian Animation State Generator

    Extracts animation/behavior states from Arena pedestrian detections.
    States include: IDLE, WALKING, RUNNING, PANIC, SURPRISED, CURIOUS, THREATENING.

    Technical Specifications:
    - Input: Arena pedestrian detections
    - Output: Array of animation state codes (uint8)

    Output Format: np.ndarray of shape (N,) with state codes [0-6]

    Applications: Behavior-aware navigation, pedestrian intention prediction.
    """

    requires = {
        "arena_people_data": ArenaPedestrianDetections,
    }

    def __init__(self, name: str, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._animation_states_buffer = None
        self._last_num_peds = 0

    def _generate(
        self,
        arena_people_data: arena_people_msgs.PedestrianFrame,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> ArenaPedestrianStates:
        """Extracts animation states from Arena pedestrian data.

        Args:
            arena_people_data: Arena pedestrian detections
            simulation_state_container: Simulation state (unused)
            **kwargs: Additional keyword arguments (unused)

        Returns:
            ArenaPedestrianStates: np.ndarray of animation state codes
        """
        if not arena_people_data or not arena_people_data.id:
            return np.array([], dtype=np.uint8)

        num_peds = len(arena_people_data.id)
        if self._animation_states_buffer is None or self._last_num_peds != num_peds:
            self._animation_states_buffer = np.empty(num_peds, dtype=np.uint8)
            self._last_num_peds = num_peds

        # Direct buffer population - avoids intermediate list
        self._animation_states_buffer[:] = np.frombuffer(arena_people_data.animation_state, dtype=np.uint8)

        return self._animation_states_buffer


class ObjectPoseTFGenerator(Generator[Pose3D]):
    """Pose [x, y, z, qx, qy, qz, qw] of source_frame in target_frame from the TF tree."""

    requires = {}

    WARN_PERIOD_S = 10.0

    def __init__(
        self,
        name: str,
        node: rclpy.Node | None = None,
        source_frame: str = "",
        target_frame: str = "map",
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)

        if not node:
            raise ValueError("ObjectPoseTFGenerator requires a ROS 2 node.")
        if not source_frame:
            raise ValueError("ObjectPoseTFGenerator requires a non-empty source_frame.")

        self._node = node
        self._tf_buffer = tf2_ros.Buffer(node=self._node)
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self._node)

        self.SOURCE_FRAME: str = source_frame
        self.TARGET_FRAME: str = target_frame

        self._last_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self._is_initialized = False
        self._last_warn = -math.inf

    def _warn(self, message: str) -> None:
        now = time.monotonic()
        if now - self._last_warn < self.WARN_PERIOD_S:
            return
        self._last_warn = now
        self._node.get_logger().warn(message)

    def _generate(self, **kwargs: Any) -> Pose3D:
        if not self._is_initialized:
            try:
                if not self._tf_buffer.can_transform(
                    self.TARGET_FRAME,
                    self.SOURCE_FRAME,
                    rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=0.0),
                ):
                    self._warn(f"Waiting for transform from '{self.SOURCE_FRAME}' to '{self.TARGET_FRAME}'")
                    return self._last_pose
                self._is_initialized = True
            except tf2_ros.TransformException as e:
                self._warn(f"Could not get transform from '{self.SOURCE_FRAME}' to '{self.TARGET_FRAME}': {e}")
                return self._last_pose

        try:
            transform_stamped = self._tf_buffer.lookup_transform(
                self.TARGET_FRAME,
                self.SOURCE_FRAME,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.0),
            )
            trans = transform_stamped.transform.translation
            rot = transform_stamped.transform.rotation

            self._last_pose = np.array(
                [trans.x, trans.y, trans.z, rot.x, rot.y, rot.z, rot.w],
                dtype=np.float32,
            )
        except tf2_ros.TransformException as e:
            self._warn(f"Could not transform '{self.SOURCE_FRAME}' to '{self.TARGET_FRAME}': {e}")

        return self._last_pose


class GraspPointGenerator(Generator[Pose3D]):
    """Midpoint of the fingertips with the end effector orientation."""

    requires = {
        "left_finger_tip_pose": Pose3D,
        "right_finger_tip_pose": Pose3D,
        "end_effector_pose": Pose3D,
    }

    def __init__(
        self,
        name: str,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self._last_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    def _generate(
        self,
        left_finger_tip_pose: Pose3D,
        right_finger_tip_pose: Pose3D,
        end_effector_pose: Pose3D,
        **kwargs: Any,
    ) -> Pose3D:
        if any(is_untracked_pose(pose) for pose in (left_finger_tip_pose, right_finger_tip_pose, end_effector_pose)):
            return self._last_pose

        self._last_pose = np.concatenate(
            [
                0.5 * (left_finger_tip_pose[:3] + right_finger_tip_pose[:3]),
                end_effector_pose[3:7],
            ]
        ).astype(np.float32)
        return self._last_pose


class GripperTargetRelativePoseGenerator(Generator[RelativePose3D]):
    """Target pose expressed in the grasp-point frame."""

    requires = {
        "grasp_point": Pose3D,
        "manipulation_target": ManipulationTargetSpec,
    }

    NEUTRAL = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    def __init__(self, name: str, direction_epsilon: float = 0.05, **kwargs: Any):
        super().__init__(name, **kwargs)
        self._direction_epsilon = direction_epsilon
        self._last_direction: np.ndarray | None = None

    def _generate(
        self,
        grasp_point: Pose3D,
        manipulation_target: ManipulationTarget,
        **kwargs: Any,
    ) -> RelativePose3D:
        target_pose = None if manipulation_target is None else manipulation_target.target_object_pose
        if target_pose is None:
            self._last_direction = None
            return self.NEUTRAL.copy()

        inverse = R.from_quat(grasp_point[3:7]).inv()

        delta = target_pose[:3] - grasp_point[:3]
        distance = float(np.linalg.norm(delta))

        if distance > self._direction_epsilon:
            self._last_direction = delta / distance
            position = inverse.apply(delta)
        elif self._last_direction is not None:
            position = inverse.apply(self._last_direction * distance)
        else:
            position = np.array([0.0, 0.0, distance], dtype=np.float32)

        orientation = (inverse * R.from_quat(target_pose[3:7])).as_quat()

        return np.concatenate([position, orientation]).astype(np.float32)


class GraspDistanceAngleGenerator(Generator[DistanceAngleMetrics]):
    """Distance and approach-angle error from the grasp point to the target."""

    requires = {
        "gripper_target_relative_pose": RelativePose3D,
    }

    def _generate(
        self,
        gripper_target_relative_pose: RelativePose3D | None,
        **kwargs: Any,
    ) -> DistanceAngleMetrics:
        if gripper_target_relative_pose is None:
            return np.array([0.0, 0.0], dtype=np.float32)

        position = gripper_target_relative_pose[:3]
        distance = float(np.linalg.norm(position))

        if distance < 1e-6:
            return np.array([distance, 0.0], dtype=np.float32)

        direction = position / distance
        error = float(np.arctan2(np.hypot(direction[0], direction[1]), direction[2]))
        return np.array([distance, error], dtype=np.float32)


class ArenaPedestrianTypeGenerator(Generator[PedestrianTypeArray]):
    """Type code per Arena pedestrian, all of type 0."""

    requires = {
        "arena_people_data": ArenaPedestrianDetections,
    }

    def _generate(
        self,
        arena_people_data: arena_people_msgs.PedestrianFrame,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianTypeArray:
        if not arena_people_data:
            return np.array([], dtype=np.int32)
        return np.zeros(len(arena_people_data.id), dtype=np.int32)


class ArenaPedestrianTypeDistanceGenerator(Generator[PedestrianTypeMinDistances]):
    """Minimum distance to the Arena pedestrians, keyed by their type 0."""

    requires = {
        "pedestrian_relative_locations": PedestrianRelativeLocations,
    }

    def _generate(
        self,
        pedestrian_relative_locations: PedestrianRelativeLocations,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianTypeMinDistances:
        if len(pedestrian_relative_locations) == 0:
            return {}
        return {0: float(np.linalg.norm(pedestrian_relative_locations, axis=1).min())}


class CrowdTimeToContactGenerator(Generator[CrowdTimeToContact]):
    """Time to contact against the measured robot velocity: minimum, second minimum, count under `imminent`, minimum ahead."""

    requires = {
        "pedestrian_relative_locations": PedestrianRelativeLocations,
        "pedestrian_relative_velocities": PedestrianRelativeVelocities,
        "robot_twist": RobotVelocity,
    }

    def __init__(
        self,
        name: str,
        pedestrian_radius: float = 0.3,
        horizon: float = 10.0,
        max_range: float = 12.0,
        imminent: float = 3.0,
        ahead_half_width: float = 1.5,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self.pedestrian_radius = pedestrian_radius
        self.horizon = horizon
        self.max_range = max_range
        self.imminent = imminent
        self.ahead_half_width = ahead_half_width

    def _generate(
        self,
        pedestrian_relative_locations: PedestrianRelativeLocations,
        pedestrian_relative_velocities: PedestrianRelativeVelocities,
        robot_twist: RobotVelocity,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> CrowdTimeToContact:
        out = np.array([self.horizon, self.horizon, 0.0, self.horizon], dtype=np.float32)
        if len(pedestrian_relative_locations) == 0 or len(pedestrian_relative_velocities) == 0:
            return out
        positions = np.asarray(pedestrian_relative_locations, dtype=np.float64).reshape(-1, 2)
        velocities = np.asarray(pedestrian_relative_velocities, dtype=np.float64).reshape(-1, 2)
        in_range = np.hypot(positions[:, 0], positions[:, 1]) <= self.max_range
        positions, velocities = positions[in_range], velocities[in_range]
        if len(positions) == 0:
            return out
        relative = velocities - np.asarray(robot_twist[:2], dtype=np.float64)
        ttc = time_to_contact(
            positions,
            relative,
            contact_radius=simulation_state_container.robot_radius + self.pedestrian_radius,
            horizon=self.horizon,
        )
        ordered = np.sort(ttc)
        ahead = (positions[:, 0] > 0.0) & (np.abs(positions[:, 1]) < self.ahead_half_width)
        out[0] = ordered[0]
        out[1] = ordered[1] if len(ordered) > 1 else self.horizon
        out[2] = float(np.count_nonzero(ttc < self.imminent))
        out[3] = ttc[ahead].min() if ahead.any() else self.horizon
        return out


class GraspStateGenerator(Generator[GraspState]):
    """Grasp state generated from contact sensors."""

    requires = {
        "left_fingertip_contact": ContactDataSpec,
        "right_fingertip_contact": ContactDataSpec,
    }

    HOLD_S = 0.1

    def __init__(
        self,
        name: str,
        node: rclpy.Node | None = None,
        left_frame: str = "",
        right_frame: str = "",
        target_frame: str = "odom",
        inside_tolerance: float = 0.0,
        min_normal_alignment: float = 0.5,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        if not node:
            raise ValueError("GraspStateGenerator requires a ROS 2 node.")
        if not left_frame or not right_frame:
            raise ValueError("GraspStateGenerator requires left_frame and right_frame.")

        self._buffer = tf2_ros.Buffer(node=node)
        self._listener = tf2_ros.TransformListener(self._buffer, node)
        self._left, self._right, self._target_frame = left_frame, right_frame, target_frame
        self._tol, self._align = inside_tolerance, min_normal_alignment
        self._last_frames: tuple[np.ndarray, np.ndarray] | None = None
        self._last_ok = 0.0

    def _lookup(self) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            left = self._buffer.lookup_transform(
                self._target_frame,
                self._left,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.0),
            )
            right = self._buffer.lookup_transform(
                self._target_frame,
                self._right,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.0),
            )
        except tf2_ros.TransformException:
            return None

        p_left = np.array(
            [left.transform.translation.x, left.transform.translation.y, left.transform.translation.z], dtype=np.float64
        )
        p_right = np.array(
            [right.transform.translation.x, right.transform.translation.y, right.transform.translation.z],
            dtype=np.float64,
        )

        return p_left, p_right

    def _inward(
        self, reading: ContactData, p_own: np.ndarray, p_other: np.ndarray, tol: float, min_align: float
    ) -> tuple[ContactPoint, ...]:
        """Contacts on the jaw-facing side of one pad."""
        axis = p_other - p_own
        length = np.linalg.norm(axis)
        if length < 1e-6:
            return ()
        axis /= length
        out = []
        for c in reading.contacts:
            aligned = np.linalg.norm(c.normal) < 1e-6 or abs(c.normal @ axis) >= min_align
            if aligned and (c.position - p_own) @ axis > tol:
                out.append(c)
        return tuple(out)

    def _model(self, name: str) -> str:
        return name.split("::", 1)[0]

    def _generate(
        self, left_fingertip_contact: ContactData, right_fingertip_contact: ContactData, **kwargs: Any
    ) -> GraspState:

        frames = self._lookup()
        now = time.monotonic()
        if frames is None:
            if self._last_frames is None or now - self._last_ok >= self.HOLD_S:
                return GraspState()
            frames = self._last_frames
        else:
            self._last_frames, self._last_ok = frames, now

        p_left, p_right = frames
        left = self._inward(left_fingertip_contact, p_left, p_right, self._tol, self._align)
        right = self._inward(right_fingertip_contact, p_right, p_left, self._tol, self._align)

        common = {self._model(c.other) for c in left} & {self._model(c.other) for c in right}
        common.discard("")
        if not common:
            return GraspState()
        return GraspState(other=tuple(sorted(common)))


class ManipulationTargetGenerator(Generator[ManipulationTarget]):
    """Current or last manipulation target named by the task phase, with live map-frame pose.

    Once an object is named it stays latched across later phases without a
    target until a new object is named or the episode changes.
    """

    requires = {
        "task_phase": TaskPhaseStateSpec,
    }

    KEYS = (
        PhaseObject.KEY_OBJECT,
        PhaseObject.KEY_FRAME,
        PhaseObject.KEY_TARGET,
    )

    def __init__(
        self,
        name: str,
        node: rclpy.Node | None = None,
        target_frame: str = "map",
        latch: bool = True,
        keys: Sequence[str] | None = None,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        if node is None:
            raise ValueError("ManipulationTargetGenerator requires a ROS 2 node.")

        self._target_frame = target_frame
        self._latch = latch
        self._keys = tuple(self.KEYS if keys is None else keys)
        self._tf_buffer = tf2_ros.Buffer(node=node)
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)

        self._episode: str | None = None
        self._latched: PhaseObjectState | None = None

    def _select(self, task_phase: TaskPhaseState) -> PhaseObjectState | None:
        if task_phase.phase is None or task_phase.phase < 0:
            return None
        by_key = {obj.key: obj for obj in task_phase.objects}
        return next((by_key[key] for key in self._keys if key in by_key), None)

    def _lookup_pose(self, frame: str) -> Pose3D | None:
        if not frame:
            return None
        try:
            transform = self._tf_buffer.lookup_transform(
                self._target_frame,
                frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.0),
            )
        except tf2_ros.TransformException:
            return None

        p = transform.transform.translation
        q = transform.transform.rotation
        return np.array(
            [p.x, p.y, p.z, q.x, q.y, q.z, q.w],
            dtype=np.float32,
        )

    def _generate(
        self,
        task_phase: TaskPhaseState,
        **kwargs: Any,
    ) -> ManipulationTarget:
        if task_phase is None:
            raise ValueError("ManipulationTargetGenerator requires a TaskPhaseState, got None")

        # clear latch on new episode
        if task_phase.episode != self._episode:
            self._episode = task_phase.episode
            self._latched = None

        obj = self._select(task_phase)
        if obj is not None and obj.name:
            self._latched = obj
        elif not self._latch:
            self._latched = None

        if self._latched is None:
            return ManipulationTarget()

        return ManipulationTarget(
            target_object_name=self._latched.name,
            target_object_pose=self._lookup_pose(self._latched.frame),
            target_object_frame=self._latched.frame or None,
            target_object_link=self._latched.link or None,
            target_object_key=self._latched.key or None,
            episode=task_phase.episode,
            phase=task_phase.phase,
            phase_kind=task_phase.kind,
        )


class CrowdReachabilityGenerator(Generator[CrowdReachability]):
    """Share of the robot's candidate velocities that lead to contact within `horizon`: largest, second largest, count above one half, union."""

    requires = {
        "pedestrian_relative_locations": PedestrianRelativeLocations,
        "pedestrian_relative_velocities": PedestrianRelativeVelocities,
    }

    def __init__(
        self,
        name: str,
        pedestrian_radius: float = 0.3,
        horizon: float = 3.0,
        max_range: float = 12.0,
        max_speed: float | None = None,
        speed_fractions: tuple[float, ...] = (0.0, 0.5, 1.0),
        num_headings: int = 16,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self.pedestrian_radius = pedestrian_radius
        self.horizon = horizon
        self.max_range = max_range
        self.max_speed = max_speed
        self.speed_fractions = tuple(speed_fractions)
        self.num_headings = num_headings
        self._candidates: dict[float, np.ndarray] = {}

    def _candidates_for(self, max_speed: float) -> np.ndarray:
        if max_speed not in self._candidates:
            self._candidates[max_speed] = candidate_velocities(max_speed, self.speed_fractions, self.num_headings)
        return self._candidates[max_speed]

    def _generate(
        self,
        pedestrian_relative_locations: PedestrianRelativeLocations,
        pedestrian_relative_velocities: PedestrianRelativeVelocities,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> CrowdReachability:
        if len(pedestrian_relative_locations) == 0 or len(pedestrian_relative_velocities) == 0:
            return np.zeros(4, dtype=np.float32)
        positions = np.asarray(pedestrian_relative_locations, dtype=np.float64).reshape(-1, 2)
        velocities = np.asarray(pedestrian_relative_velocities, dtype=np.float64).reshape(-1, 2)
        in_range = np.hypot(positions[:, 0], positions[:, 1]) <= self.max_range
        max_speed = self.max_speed if self.max_speed is not None else simulation_state_container.max_linear_vel
        return reachability_scalars(
            positions[in_range],
            velocities[in_range],
            self._candidates_for(float(max_speed)),
            contact_radius=simulation_state_container.robot_radius + self.pedestrian_radius,
            horizon=self.horizon,
        )


class PedestrianTubeValueGenerator(Generator[PedestrianTubeValues]):
    """HJ backward-reachable-tube value per pedestrian, looked up in the table solved for the policy's speed and turn-rate bound."""

    requires = {
        "pedestrian_relative_locations": PedestrianRelativeLocations,
        "pedestrian_relative_velocities": PedestrianRelativeVelocities,
    }

    def __init__(self, name: str, pedestrian_radius: float = 0.3, **kwargs: Any):
        super().__init__(name, **kwargs)
        self.pedestrian_radius = pedestrian_radius
        self._tube: ReachabilityTube | None = None

    def _generate(
        self,
        pedestrian_relative_locations: PedestrianRelativeLocations,
        pedestrian_relative_velocities: PedestrianRelativeVelocities,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> PedestrianTubeValues:
        if len(pedestrian_relative_locations) == 0 or len(pedestrian_relative_velocities) == 0:
            return np.array([], dtype=np.float32)
        if self._tube is None:
            self._tube = ReachabilityTube.for_bound(
                simulation_state_container.max_linear_vel, simulation_state_container.max_angular_vel
            )
        positions = np.asarray(pedestrian_relative_locations, dtype=np.float64).reshape(-1, 2)
        velocities = np.asarray(pedestrian_relative_velocities, dtype=np.float64).reshape(-1, 2)
        speed = np.hypot(velocities[:, 0], velocities[:, 1])
        psi = np.where(speed >= 1e-4, np.arctan2(velocities[:, 1], velocities[:, 0]), 0.0)
        cos_psi, sin_psi = np.cos(psi), np.sin(psi)
        x = cos_psi * positions[:, 0] + sin_psi * positions[:, 1]
        y = -sin_psi * positions[:, 0] + cos_psi * positions[:, 1]
        theta = np.mod(-psi + np.pi, 2 * np.pi) - np.pi
        contact_radius = simulation_state_container.robot_radius + self.pedestrian_radius
        return self._tube.value(x, y, theta, speed, contact_radius).astype(np.float32)


class CrowdReachabilityTubeGenerator(Generator[CrowdReachabilityTube]):
    """HJ reachability tube across pedestrians: minimum, second minimum, count inside the tube, minimum ahead."""

    requires = {
        "pedestrian_relative_locations": PedestrianRelativeLocations,
        "pedestrian_tube_values": PedestrianTubeValues,
    }

    def __init__(
        self,
        name: str,
        value_cap: float = 1.5,
        count_cap: int = 10,
        max_range: float = 12.0,
        ahead_half_width: float = 1.5,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self.value_cap = value_cap
        self.count_cap = count_cap
        self.max_range = max_range
        self.ahead_half_width = ahead_half_width

    def _generate(
        self,
        pedestrian_relative_locations: PedestrianRelativeLocations,
        pedestrian_tube_values: PedestrianTubeValues,
        simulation_state_container: AgentParameters,
        **kwargs: Any,
    ) -> CrowdReachabilityTube:
        out = np.array([self.value_cap, self.value_cap, 0.0, self.value_cap], dtype=np.float32)
        if len(pedestrian_tube_values) == 0:
            return out
        positions = np.asarray(pedestrian_relative_locations, dtype=np.float64).reshape(-1, 2)
        values = np.asarray(pedestrian_tube_values, dtype=np.float32)
        in_range = np.hypot(positions[:, 0], positions[:, 1]) <= self.max_range
        positions, values = positions[in_range], values[in_range]
        if len(values) == 0:
            return out
        if not np.isfinite(values).all():
            warn("Non-finite reachability tube value; replacing with the cap.", stacklevel=2)
            values = np.nan_to_num(values, nan=self.value_cap, posinf=self.value_cap, neginf=-self.value_cap)
        ordered = np.sort(values)
        ahead = (positions[:, 0] > 0.0) & (np.abs(positions[:, 1]) < self.ahead_half_width)
        ahead_values = values[ahead]
        out[0] = np.clip(ordered[0], -self.value_cap, self.value_cap)
        out[1] = np.clip(ordered[1], -self.value_cap, self.value_cap) if len(ordered) > 1 else self.value_cap
        out[2] = min(float(np.count_nonzero(values <= 0.0)), self.count_cap)
        out[3] = np.clip(ahead_values.min(), -self.value_cap, self.value_cap) if ahead.any() else self.value_cap
        return out
