"""Ctrl-C during a training and its saves, with real SIGINTs."""

from __future__ import annotations

import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from test_dreamerv3 import _dreamer_agent

from rosnav_rl.utils import interrupts
from rosnav_rl.utils.interrupts import handle_interrupts, saving


def _press() -> None:
    signal.raise_signal(signal.SIGINT)


def test_the_signals_of_one_press_interrupt_once():
    with handle_interrupts():
        with pytest.raises(KeyboardInterrupt):
            _press()
        _press()


def test_a_press_during_a_save_waits_for_the_file(tmp_path: Path):
    with handle_interrupts(), pytest.raises(KeyboardInterrupt), saving(tmp_path / "model.zip") as (model,):
        _press()
        _press()
        model.write_text("new")

    assert [path.name for path in tmp_path.iterdir()] == ["model.zip"]
    assert (tmp_path / "model.zip").read_text() == "new"


def test_a_later_press_quits_a_save_and_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(interrupts, "REPEAT_S", 0.05)
    (tmp_path / "model.zip").write_text("old")

    with handle_interrupts(), pytest.raises(KeyboardInterrupt), saving(tmp_path / "model.zip") as (model,):
        model.write_text("half")
        _press()
        time.sleep(0.1)
        _press()

    assert [path.name for path in tmp_path.iterdir()] == ["model.zip"]
    assert (tmp_path / "model.zip").read_text() == "old"


def test_the_previous_handler_is_back_afterwards():
    before = signal.getsignal(signal.SIGINT)

    with handle_interrupts(), handle_interrupts():
        assert signal.getsignal(signal.SIGINT) is not before

    assert signal.getsignal(signal.SIGINT) is before


class _InterruptedEnv:
    """Env whose first reset gets a Ctrl-C."""

    id = "interrupted"
    lockstep = False

    def reset(self) -> None:
        _press()

    def close(self) -> None:
        _press()


def test_an_interrupted_dreamer_training_saves_its_model(tmp_path: Path):
    agent = _dreamer_agent(tmp_path)
    dreamer = agent.model._model
    assert dreamer is not None
    from rosnav_rl.model.dreamerv3.helper import train

    env = _InterruptedEnv()
    with handle_interrupts(), pytest.raises(KeyboardInterrupt):
        train(
            agent.model._algorithm_cfg,
            dreamer,
            [env],
            [env],
            {},
            {},
            agent.model._logger,
            iter(()),
            tmp_path,
            is_image_available=False,
        )

    saved = torch.load(tmp_path / "latest.pt", weights_only=False)["agent_state_dict"]
    assert saved.keys() == dreamer.state_dict().keys()
    assert all(np.array_equal(saved[key].cpu(), value.cpu()) for key, value in dreamer.state_dict().items())
