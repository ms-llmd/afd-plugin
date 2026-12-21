# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-only tests of the FFN service backend in AsyncAfdEPConnector async mode."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

from tests.unit.fakes.afdep import (  # noqa: E402
    install_fake_afdep,
    uninstall_fake_afdep,
)

install_fake_afdep()
try:
    from afd_plugin.ffn_faas.platforms.gpu import backend as backend_module
    from afd_plugin.v1.worker.ffn_async_routed_experts_model_runner import (  # noqa: E402
        GPUFFNAsyncRoutedExpertsModelRunner,
    )
finally:
    uninstall_fake_afdep()


def _async_runner(events: list, *, steps_to_stop: int):
    """A runner that reports False once the agreed stop step is done."""
    runner = object.__new__(GPUFFNAsyncRoutedExpertsModelRunner)
    remaining = iter([True] * steps_to_stop + [False])

    def step(*, cancel_requested):
        events.append(("step", cancel_requested()))
        return next(remaining)

    def request_stop() -> int:
        events.append("request_stop")
        return 9

    runner.request_stop = request_stop
    runner.execute_connector_driven_step = step
    runner.drain = lambda: events.append("drain")
    runner.session = SimpleNamespace(finish_receiver=lambda: events.append("finish"))
    runner.mark_receiver_exited = lambda: events.append("exited")
    return runner


def _backend(runner, *, receiving: bool):
    backend = object.__new__(backend_module.DeepEPM2NFFNBackend)
    backend.runner = runner
    backend._cancel_requested = threading.Event()
    backend._async = True
    backend._receiving = receiving
    return backend


def test_async_receiver_exit_runs_to_the_agreed_stop_step():
    """Purpose: after the service loop leaves on a host stop, the receiver
    should agree a stop step, keep stepping until the runner reports it done,
    drain, and only then record its exit.

    Why: every rank must issue the same steps before the lanes close
    collectively; the service loop itself stops at the host request.
    """
    events: list = []
    backend = _backend(_async_runner(events, steps_to_stop=2), receiving=True)

    backend.receiver_exited()

    assert events == [
        "request_stop",
        ("step", False),
        ("step", False),
        ("step", False),
        "drain",
        "finish",
        "exited",
    ]


def test_async_receiver_exit_before_serving_runs_no_step():
    """Purpose: a stop before the receiver started should record the exit
    without stepping."""
    events: list = []
    backend = _backend(_async_runner(events, steps_to_stop=2), receiving=False)

    backend.receiver_exited()

    assert events == ["exited"]


def test_async_cancel_proposes_the_stop_step_and_steps_ignore_local_requests():
    """Purpose: a host stop should propose the stop step instead of closing a
    control plane, and the steps should never end on the local request.

    Why: async mode has no control plane, and a rank that stops early would
    leave the others waiting on the GPU.
    """
    events: list = []
    backend = _backend(_async_runner(events, steps_to_stop=1), receiving=True)

    backend.cancel_receive()

    assert backend.execute_step() is True
    assert events == ["request_stop", ("step", False)]
