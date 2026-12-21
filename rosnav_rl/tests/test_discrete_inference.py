"""A non-recurrent agent with a discrete action space answers an observation with one of its discrete commands."""

from __future__ import annotations

import numpy as np

from rosnav_rl.cfg.action_spaces import DifferentialDriveActionSpace
from rosnav_rl.cfg.agent import AgentConfig
from rosnav_rl.cfg.parameters import AgentParameters
from rosnav_rl.model.stable_baselines3.cfg import PPO_Cfg, StableBaselinesCfg
from rosnav_rl.model.stable_baselines3.cfg.ppo import PPO_Algorithm_Cfg
from rosnav_rl.rl_agent import RL_Agent
from rosnav_rl.utils.utils import make_mock_env

BEAMS = 720
ACTIONS = [{"linear": 0.3, "angular": 0.0}, {"linear": 0.0, "angular": 0.5}, {"linear": 0.0, "angular": -0.5}]


def _agent() -> RL_Agent:
    agent = RL_Agent(
        AgentConfig(
            name="discrete_inference",
            action_space=DifferentialDriveActionSpace(discrete_actions=ACTIONS),
            parameters=AgentParameters(
                laser_num_beams=BEAMS, robot_radius=0.4, min_translational_vel=0.0, max_translational_vel=0.0
            ),
            framework=StableBaselinesCfg(
                algorithm=PPO_Cfg(architecture_name="AGENT_5", parameters=PPO_Algorithm_Cfg(device="cpu", seed=3))
            ),
        )
    )
    agent.initialize_model(make_mock_env(ns="", space_manager=agent.space_manager))
    return agent


def _scene() -> dict:
    velocities = np.array([[0.4, 0.3], [-0.6, -0.2]], dtype=np.float32)
    return {
        "front_laser": np.linspace(1.0, 9.0, BEAMS, dtype=np.float32),
        "is_terminal": False,
        "pedestrian_relative_locations": np.array([[1.4, -1.1], [4.1, 2.6]], dtype=np.float32),
        "pedestrian_relative_velocities": velocities,
        "pedestrian_vel_x": velocities[:, 0],
        "pedestrian_vel_y": velocities[:, 1],
        "pedestrian_types": np.zeros(2, dtype=np.int32),
        "pedestrian_social_states": np.array([1, 2], dtype=np.int32),
        "dist_angle_to_subgoal": np.array([3.0, 0.6], dtype=np.float32),
        "last_action": np.array([0.2, 0.0, -0.4], dtype=np.float32),
    }


def test_a_discrete_agent_commands_one_of_its_discrete_actions():
    command = _agent().get_action(_scene())
    assert [command[0], command[2]] in [[a["linear"], a["angular"]] for a in ACTIONS]
    assert command[1] == 0.0


def test_a_discrete_action_decodes_from_a_scalar_or_one_element_index():
    space = DifferentialDriveActionSpace(discrete_actions=ACTIONS)
    for index in (np.array(2), np.array([2])):
        np.testing.assert_array_equal(space.decode(index), [0.0, 0.0, -0.5])
