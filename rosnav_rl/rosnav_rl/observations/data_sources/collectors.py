"""
This module contains all Collector classes.

Collectors are data sources that subscribe to external sources (e.g., ROS topics)
and preprocess the raw data into a clean, usable format.
"""

import threading
from functools import partial
from typing import Any

import action_msgs.msg as action_msgs
import arena_people_msgs.msg as arena_people_msgs
import control_msgs.action as control_actions
import control_msgs.msg as control_msgs
import geometry_msgs.msg as geometry_msgs
import nav2_msgs.msg as nav2_msgs
import nav_msgs.msg as nav_msgs
import numpy as np
import people_msgs.msg as people_msgs
import ros_gz_interfaces.msg as ros_gz_interfaces
import sensor_msgs.msg as sensor_msgs
import std_msgs.msg as std_msgs
import trajectory_msgs.msg as trajectory_msgs
import unique_identifier_msgs.msg as unique_identifier_msgs
from rclpy.client import Client
from rclpy.node import Node
from rclpy.qos import qos_profile_action_status_default
from rclpy.subscription import Subscription
from rclpy.task import Future

from ..utils.pose import Pose2DType, pose3d_to_pose2d
from ..utils.types import (
    ArenaPedestrianDetections,
    ArmActionTrajectory,
    ContactData,
    ContactPoint,
    GripperState,
    ImageData,
    JointStates,
    LidarRanges,
    NavigationPath,
    PedestrianDetections,
    Pose2D,
    RobotVelocity,
    SafetyStatus,
)
from .base import Collector


class LaserScanCollector(Collector[sensor_msgs.LaserScan, LidarRanges]):
    """
    Collects and preprocesses laser scan data from a ROS topic.
    """

    def _preprocess(self, msg: sensor_msgs.LaserScan) -> LidarRanges:
        if len(msg.ranges) == 0:
            return np.array([])
        laser = np.array(msg.ranges, np.float32)
        laser[np.isnan(laser)] = msg.range_max
        laser[np.isinf(laser)] = msg.range_max
        return laser


class OdometryCollector(Collector[nav_msgs.Odometry, Pose2D]):
    """
    Collects and preprocesses robot pose data from the odometry topic.
    """

    def _preprocess(self, msg: nav_msgs.Odometry) -> Pose2D:
        pose3d: geometry_msgs.Pose = msg.pose.pose
        pose2d = pose3d_to_pose2d(pose3d)
        return np.array((pose2d.x, pose2d.y, pose2d.theta), dtype=Pose2DType)


class PoseStampedCollector(Collector[geometry_msgs.PoseStamped, Pose2D]):
    """
    Collects and preprocesses the goal pose.
    """

    def _preprocess(self, msg: geometry_msgs.PoseStamped) -> Pose2D:
        pose3d: geometry_msgs.Pose = msg.pose
        pose2d = pose3d_to_pose2d(pose3d)
        return np.array((pose2d.x, pose2d.y, pose2d.theta), dtype=Pose2DType)


class TwistCollector(Collector[geometry_msgs.Twist, RobotVelocity]):
    """
    Collects the last action sent to the robot.
    """

    def _preprocess(self, msg: geometry_msgs.Twist) -> RobotVelocity:
        return np.array((msg.linear.x, msg.linear.y, msg.angular.z))


class OdometryTwistCollector(Collector[nav_msgs.Odometry, RobotVelocity]):
    """
    Collects the measured robot velocity in the base frame from the odometry topic.
    """

    def _preprocess(self, msg: nav_msgs.Odometry) -> RobotVelocity:
        twist = msg.twist.twist
        return np.array((twist.linear.x, twist.linear.y, twist.angular.z), dtype=np.float32)


class CollisionMonitorStateCollector(Collector[nav2_msgs.CollisionMonitorState, SafetyStatus]):
    """
    Collects the collision monitor state.
    """

    def __init__(self, name: str, topic: str, state_key: str, **kwargs: Any):
        self.state_key = state_key
        super().__init__(name, topic, **kwargs)

    def _preprocess(self, msg: nav2_msgs.CollisionMonitorState) -> SafetyStatus:
        return self.state_key == msg.polygon_name


class PathCollector(Collector[nav_msgs.Path, NavigationPath]):
    """
    Collects the path from the navigation stack.
    """

    def _preprocess(self, msg: nav_msgs.Path) -> NavigationPath:
        if not msg.poses:
            return np.empty((0, 2), dtype=np.float32)

        plan = np.empty((len(msg.poses), 2), dtype=np.float32)
        for i, stamped_pose in enumerate(msg.poses):
            plan[i, 0] = stamped_pose.pose.position.x
            plan[i, 1] = stamped_pose.pose.position.y
        return plan


class ImageColorCollector(Collector[sensor_msgs.Image, ImageData]):
    """A class that collects color images as observations."""

    def _preprocess(self, msg: sensor_msgs.Image) -> ImageData:
        """
        Preprocesses the image message and returns the processed image.

        Args:
            msg (sensor_msgs.Image): The image message to preprocess.

        Returns:
            ImageData: The processed image as HWC or CHW format.
        """
        if not msg.data:
            return np.array([])

        # Convert image data to numpy array
        if msg.encoding in ["rgb8", "bgr8"]:
            dtype = np.uint8
            channels = 3
        elif msg.encoding in ["rgba8", "bgra8"]:
            dtype = np.uint8
            channels = 4
        elif msg.encoding == "mono8":
            dtype = np.uint8
            channels = 1
        elif msg.encoding in ["32FC1", "mono32"]:
            dtype = np.float32
            channels = 1
        elif msg.encoding in ["32FC3"]:
            dtype = np.float32
            channels = 3
        else:
            # Default fallback
            dtype = np.uint8
            channels = 3

        # Reshape image data
        image_array = np.frombuffer(msg.data, dtype=dtype)

        if channels > 1:
            image_array = image_array.reshape((msg.height, msg.width, channels))
            # Convert to CHW format (channels first)
            return image_array.transpose((2, 0, 1))
        else:
            return image_array.reshape((msg.height, msg.width))


class PeopleCollector(Collector[people_msgs.People, PedestrianDetections]):
    """A class that collects information about people in the environment."""

    def _preprocess(self, msg: people_msgs.People) -> people_msgs.People:
        return msg


class ArenaPedestrianCollector(Collector[arena_people_msgs.PedestrianFrame, ArenaPedestrianDetections]):
    """A class that collects information about pedestrians from Arena simulator.

    Processes arena_people_msgs/PedestrianFrame messages which include:
    - Header with timestamp
    - Parallel arrays with one row per pedestrian:
      - name: Pedestrian identifier
      - id: Unique ID
      - position, orientation: Full 3D pose
      - linear, angular: Velocities
      - animation_state: Behavioral state (IDLE, WALKING, RUNNING, etc.)
    """

    def _preprocess(self, msg: arena_people_msgs.PedestrianFrame) -> arena_people_msgs.PedestrianFrame:
        return msg


class JointStateCollector(Collector[control_msgs.JointTrajectoryControllerState, JointStates]):
    """
    Collects and preprocesses joint state data from a ROS topic.
    """

    def _preprocess(self, msg: control_msgs.JointTrajectoryControllerState) -> JointStates:

        names = msg.joint_names
        positions = msg.feedback.positions

        velocities = msg.feedback.velocities if len(msg.feedback.velocities) == len(names) else [0.0] * len(names)

        efforts = msg.feedback.effort if len(msg.feedback.effort) == len(names) else [0.0] * len(names)

        return {
            name: {
                "position": float(pos),
                "velocity": float(vel),
                "effort": float(eff),
            }
            for name, pos, vel, eff in zip(names, positions, velocities, efforts, strict=False)
        }


class JointTrajectoryCollector(Collector[trajectory_msgs.JointTrajectory, ArmActionTrajectory]):
    """
    Collects and preprocesses joint trajectory data from a ROS topic.
    """

    def _preprocess(self, msg: trajectory_msgs.JointTrajectory) -> ArmActionTrajectory:

        points = list(msg.points)
        if not msg.points:
            return np.array([]), 0.0

        point = points[0]
        positions = np.asarray(point.positions, dtype=float)
        tfs = float(point.time_from_start.sec) + float(point.time_from_start.nanosec) * 1e-9

        return positions, tfs


class GripperStateCollector(Collector[control_actions.ParallelGripperCommand.Impl.FeedbackMessage, GripperState]):
    """Collects gripper state from the feedback, status and result of the gripper action."""

    _FINISHED = (
        action_msgs.GoalStatus.STATUS_SUCCEEDED,
        action_msgs.GoalStatus.STATUS_ABORTED,
        action_msgs.GoalStatus.STATUS_CANCELED,
    )

    def __init__(self, *args: Any, **kwargs: Any):
        self._lock = threading.Lock()
        self._goal_id: bytes | None = None
        self._settled_goal: bytes | None = None
        self._result_requested = False
        self._stalled = False
        self._reached_goal = False
        self._result_client: Client | None = None
        self._status_subscription: Subscription | None = None
        super().__init__(*args, **kwargs)

    def bind(self, node: Node, topic: str) -> None:
        action = topic.removesuffix("/feedback")
        self._result_client = node.create_client(
            control_actions.ParallelGripperCommand.Impl.GetResultService, f"{action}/get_result"
        )
        self._status_subscription = node.create_subscription(
            action_msgs.GoalStatusArray, f"{action}/status", self._on_status, qos_profile_action_status_default
        )

    def _on_status(self, msg: action_msgs.GoalStatusArray) -> None:
        goal_id = self.update_status(msg)
        if goal_id is None or self._result_client is None:
            return
        request = control_actions.ParallelGripperCommand.Impl.GetResultService.Request(goal_id=goal_id)
        future = self._result_client.call_async(request)
        future.add_done_callback(partial(self.take_result, goal_id))

    def update_status(self, msg: action_msgs.GoalStatusArray) -> unique_identifier_msgs.UUID | None:
        """Tracks the newest goal and returns its id once, when it has finished."""
        if not msg.status_list:
            return None
        latest = max(msg.status_list, key=lambda status: (status.goal_info.stamp.sec, status.goal_info.stamp.nanosec))
        goal_id = bytes(latest.goal_info.goal_id.uuid)
        with self._lock:
            if goal_id != self._goal_id:
                self._goal_id = goal_id
                self._result_requested = False
                self._stalled = False
                self._reached_goal = False
            if self._result_requested or latest.status not in self._FINISHED:
                return None
            self._result_requested = True
        return latest.goal_info.goal_id

    def update(self, msg: control_actions.ParallelGripperCommand.Impl.FeedbackMessage) -> None:
        """Takes the state from feedback, except for a goal whose result gave the final one."""
        with self._lock:
            if bytes(msg.goal_id.uuid) != self._settled_goal:
                super().update(msg)

    def take_result(self, goal_id: unique_identifier_msgs.UUID, done: Future) -> None:
        """Passes the answer of a result request on, reporting a call that failed."""
        if done.cancelled():
            return
        error = done.exception()
        if error is not None:
            self._report_error(f"Failed to get the gripper result: {error}", error_type=type(error).__name__)
            return
        self.update_result(goal_id, done.result())

    def update_result(
        self,
        goal_id: unique_identifier_msgs.UUID,
        response: control_actions.ParallelGripperCommand.Impl.GetResultService.Response | None,
    ) -> None:
        """Takes stalled, reached_goal and the final state from the result of the newest goal."""
        if response is None:
            return
        result = response.result
        with self._lock:
            if bytes(goal_id.uuid) != self._goal_id:
                return
            self._stalled = bool(result.stalled)
            self._reached_goal = bool(result.reached_goal)
            if len(result.state.position):
                self._value = self._state(result.state)
                self._settled_goal = self._goal_id

    def get_observation(self, obs_dict: dict[str, Any] | None = None, **kwargs: Any) -> GripperState | None:
        with self._lock:
            if self._value is None:
                return None
            return {**self._value, "stalled": self._stalled, "reached_goal": self._reached_goal}

    def _preprocess(self, msg: control_actions.ParallelGripperCommand.Impl.FeedbackMessage) -> GripperState:
        return self._state(msg.feedback.state)

    @staticmethod
    def _state(state: sensor_msgs.JointState) -> GripperState:
        return {
            "position": float(state.position[0]) if len(state.position) else 0.0,
            "effort": float(state.effort[0]) if len(state.effort) else 0.0,
            "stalled": False,
            "reached_goal": False,
        }


class ContactCollector(Collector[ros_gz_interfaces.Contacts, ContactData]):
    """Collects contact state from a Gazebo contact sensor."""

    def __init__(
        self,
        name: str,
        topic: str,
        node: Node | None = None,
        expiry: float = 0.5,
        up_to_date_required: bool = False,
        **kwargs: Any,
    ):
        if up_to_date_required:
            raise ValueError(
                "ContactCollector must not require up-to-date data: gz contact "
                "sensors stop publishing when the contact ends, so a freshness "
                "requirement would block forever."
            )

        super().__init__(name, topic, node, up_to_date_required=False, **kwargs)

        self.expiry = expiry

    def _preprocess(self, msg: ros_gz_interfaces.Contacts) -> ContactData:
        contacts: list[ContactPoint] = []

        for contact in msg.contacts:
            other: str = contact.collision2.name

            n = len(contact.positions)
            has_normal = len(contact.normals) == n
            has_depth = len(contact.depths) == n
            has_wrench = len(contact.wrenches) == n

            for i, pos in enumerate(contact.positions):
                normal = np.zeros(3, dtype=np.float32)
                if has_normal:
                    raw = contact.normals[i]
                    normal = np.array([raw.x, raw.y, raw.z], dtype=np.float32)
                    length = float(np.linalg.norm(normal))
                    if length > 1e-6:
                        normal /= length

                depth = float(contact.depths[i]) if has_depth else 0.0

                wrench = None
                if has_wrench:
                    w = contact.wrenches[i].body_1_wrench
                    wrench = np.array(
                        [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z],
                        dtype=np.float32,
                    )

                contacts.append(
                    ContactPoint(
                        other=other,
                        position=np.array([pos.x, pos.y, pos.z], dtype=np.float32),
                        normal=normal,
                        depth=depth,
                        wrench=wrench,
                    )
                )

        return ContactData(tuple(contacts))

    def get_observation(self, obs_dict: dict[str, Any] | None = None, **kwargs: Any) -> ContactData:
        """Empty once the last reading is older than expiry."""
        if self._clock is not None and self.age > self.expiry:
            return ContactData()
        return self._value if self._value is not None else ContactData()


class StampedPoseCollector(Collector[geometry_msgs.PoseStamped, geometry_msgs.PoseStamped]):
    """Collects a 3D pose with the frame and stamp it is given in."""

    resolves_message_type = False

    def _preprocess(self, msg: geometry_msgs.PoseStamped) -> geometry_msgs.PoseStamped:
        return msg


class StringCollector(Collector[std_msgs.String, str]):
    """Collects a string."""

    def _preprocess(self, msg: std_msgs.String) -> str:
        return msg.data
