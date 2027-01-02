"""Gripper state from the feedback, status and result of the gripper action."""

import threading
import time

import numpy as np
import pytest
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from control_msgs.action import ParallelGripperCommand
from rclpy.action import ActionClient, ActionServer
from rclpy.action.server import ServerGoalHandle
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import JointState

from rosnav_rl.cfg.parameters import AgentParameters
from rosnav_rl.observations.core.manager import ObservationManager
from rosnav_rl.observations.data_sources.collectors import GripperStateCollector
from rosnav_rl.observations.utils.types import GripperState

NAMESPACE = "gripper_state_test"
ACTION = "gripper_controller/gripper_cmd"
CONFIG = {
    "aliases": {},
    "datasources": {
        "gripper_state": {
            "type": "GripperStateCollector",
            "params": {"topic": f"{ACTION}/_action/feedback", "up_to_date_required": False},
        },
    },
}


def feedback(position: float, effort: float, goal: int = 1) -> ParallelGripperCommand.Impl.FeedbackMessage:
    message = ParallelGripperCommand.Impl.FeedbackMessage()
    message.goal_id.uuid = np.full(16, goal, dtype=np.uint8)
    message.feedback.state.position = [position]
    message.feedback.state.effort = [effort]
    return message


def status(goal: int, state: int, sec: int = 1) -> GoalStatus:
    entry = GoalStatus(status=state)
    entry.goal_info.goal_id.uuid = np.full(16, goal, dtype=np.uint8)
    entry.goal_info.stamp.sec = sec
    return entry


def result(
    position: float, stalled: bool = False, reached_goal: bool = False
) -> ParallelGripperCommand.Impl.GetResultService.Response:
    response = ParallelGripperCommand.Impl.GetResultService.Response(status=GoalStatus.STATUS_SUCCEEDED)
    response.result.state.position = [position]
    response.result.stalled = stalled
    response.result.reached_goal = reached_goal
    return response


@pytest.fixture
def collector() -> GripperStateCollector:
    return GripperStateCollector("gripper_state", topic=f"{ACTION}/_action/feedback")


def test_a_moving_gripper_is_neither_stalled_nor_at_its_goal(collector: GripperStateCollector) -> None:
    finished = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_EXECUTING)]))
    collector.update(feedback(0.25, 4.0))

    assert finished is None
    assert collector.message_type is ParallelGripperCommand.Impl.FeedbackMessage
    assert collector.get_observation() == {"position": 0.25, "effort": 4.0, "stalled": False, "reached_goal": False}


def test_a_finished_goal_is_asked_for_its_result_once(collector: GripperStateCollector) -> None:
    done = GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)])

    first = collector.update_status(done)
    second = collector.update_status(done)

    assert first is not None and bytes(first.uuid) == bytes([1] * 16)
    assert second is None


def test_a_goal_that_ended_at_its_target_reads_reached(collector: GripperStateCollector) -> None:
    collector.update(feedback(0.25, 4.0))
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)]))

    collector.update_result(goal_id, result(0.5, reached_goal=True))

    assert collector.get_observation() == {"position": 0.5, "effort": 0.0, "stalled": False, "reached_goal": True}


def test_a_goal_that_ended_on_an_object_reads_stalled(collector: GripperStateCollector) -> None:
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)]))

    collector.update_result(goal_id, result(0.25, stalled=True))

    observation = collector.get_observation()
    assert (observation["stalled"], observation["reached_goal"]) == (True, False)


def test_a_new_goal_clears_the_last_result(collector: GripperStateCollector) -> None:
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)]))
    collector.update_result(goal_id, result(0.5, reached_goal=True))

    collector.update_status(
        GoalStatusArray(
            status_list=[status(1, GoalStatus.STATUS_SUCCEEDED), status(2, GoalStatus.STATUS_EXECUTING, sec=2)]
        )
    )

    observation = collector.get_observation()
    assert (observation["stalled"], observation["reached_goal"]) == (False, False)


def test_feedback_after_the_result_keeps_the_final_state(collector: GripperStateCollector) -> None:
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)]))
    collector.update_result(goal_id, result(0.5, reached_goal=True))

    collector.update(feedback(0.25, 4.0))

    assert collector.get_observation() == {"position": 0.5, "effort": 0.0, "stalled": False, "reached_goal": True}


def test_feedback_of_the_next_goal_counts_before_its_first_status(collector: GripperStateCollector) -> None:
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)]))
    collector.update_result(goal_id, result(0.5, reached_goal=True))

    collector.update(feedback(0.4, 3.0, goal=2))
    collector.update_status(GoalStatusArray(status_list=[status(2, GoalStatus.STATUS_EXECUTING, sec=2)]))
    collector.update(feedback(0.25, 4.0))

    assert collector.get_observation() == {"position": 0.4, "effort": 3.0, "stalled": False, "reached_goal": False}


def test_a_reader_sees_the_flags_and_the_position_of_a_result_together(collector: GripperStateCollector) -> None:
    seen: list[GripperState | None] = []
    reader = threading.Thread(target=lambda: seen.append(collector.get_observation()))

    class ReadWhileTaken(ParallelGripperCommand.Result):
        @property
        def state(self) -> JointState:
            if reader.ident is None:
                reader.start()
                reader.join(timeout=0.5)
            return JointState(position=[0.5], effort=[6.0])

        @state.setter
        def state(self, value: JointState) -> None:
            del value

    collector.update(feedback(0.25, 4.0))
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)]))
    collector.update_result(
        goal_id, ParallelGripperCommand.Impl.GetResultService.Response(result=ReadWhileTaken(reached_goal=True))
    )
    reader.join(timeout=10.0)

    assert seen == [{"position": 0.5, "effort": 6.0, "stalled": False, "reached_goal": True}]


def test_the_result_of_a_replaced_goal_is_dropped(collector: GripperStateCollector) -> None:
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_CANCELED)]))
    collector.update_status(GoalStatusArray(status_list=[status(2, GoalStatus.STATUS_EXECUTING, sec=2)]))

    collector.update_result(goal_id, result(0.5, stalled=True))

    observation = collector.get_observation()
    assert (observation["stalled"], observation["reached_goal"]) == (False, False)


def test_a_failed_result_call_leaves_both_flags_clear(collector: GripperStateCollector) -> None:
    collector.update(feedback(0.25, 4.0))
    goal_id = collector.update_status(GoalStatusArray(status_list=[status(1, GoalStatus.STATUS_SUCCEEDED)]))
    failed = Future()
    failed.set_exception(RuntimeError("service unavailable"))

    collector.take_result(goal_id, failed)

    assert collector.get_observation() == {"position": 0.25, "effort": 4.0, "stalled": False, "reached_goal": False}


def test_a_gripper_action_server_feeds_the_observation() -> None:
    if not rclpy.ok():
        rclpy.init()
    node = Node("gripper_state_test")

    def execute(goal_handle: ServerGoalHandle) -> ParallelGripperCommand.Result:
        goal_handle.publish_feedback(ParallelGripperCommand.Feedback(state=JointState(position=[0.25], effort=[4.0])))
        goal_handle.succeed()
        return ParallelGripperCommand.Result(state=JointState(position=[0.5], effort=[6.0]), reached_goal=True)

    server = ActionServer(node, ParallelGripperCommand, f"/{NAMESPACE}/{ACTION}", execute)
    client = ActionClient(node, ParallelGripperCommand, f"/{NAMESPACE}/{ACTION}")
    manager = ObservationManager.from_config(
        config=CONFIG, node=node, ns=NAMESPACE, simulation_state_container=AgentParameters(), wait_for_obs=False
    )
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        assert client.wait_for_server(timeout_sec=30.0)
        client.send_goal_async(ParallelGripperCommand.Goal(command=JointState(position=[0.5])))
        deadline = time.monotonic() + 30.0
        observation = manager.get_observations()["gripper_state"]
        while not observation["reached_goal"] and time.monotonic() < deadline:
            time.sleep(0.05)
            observation = manager.get_observations()["gripper_state"]
        assert observation == {"position": 0.5, "effort": 6.0, "stalled": False, "reached_goal": True}
    finally:
        executor.shutdown()
        client.destroy()
        server.destroy()
        node.destroy_node()
