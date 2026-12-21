# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A stand-in for afdEP-comm's ``afdep`` package where it is not installed.

The DeepEP M2N connector's afdEP-comm transport (``deepep_m2n.afdep_comm``)
imports ``afdep`` when its module loads. The stand-in provides the names it
imports, so transport tests run on hosts without afdEP-comm; tests that build
the lanes substitute ``FakeConfig`` and ``FakeLanes``. Tests that drive the
data path on the CPU use ``RecordingLane`` and the rendezvous ``FakeStore``.
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace
from typing import Any

from tests.unit.fakes.vllm_config import M2N_HIDDEN_SIZE

# Fields of afdep.Config at the pinned afdEP-comm. The stand-in requires the
# required ones and rejects any other keyword, so a transport built with
# arguments the real Config would refuse fails here as it would on a GPU.
CONFIG_REQUIRED = (
    "capacity_tokens_per_rank",
    "hidden_size",
    "num_experts",
    "top_k",
    "ffn_ranks",
    "attention_ranks",
)
CONFIG_OPTIONAL = (
    "expert_alignment",
    "payload",
    "allow_hybrid_mode",
    "num_sms",
    "num_qps",
    "rdma_traffic_class",
    "cpu_timeout_s",
    "gpu_timeout_s",
    "ffn_ranks_per_domain",
    "do_expand",
)


class FakeConfig:
    """Records the fields the transport is configured with."""

    def __init__(self, **kwargs: object) -> None:
        missing = sorted(set(CONFIG_REQUIRED) - set(kwargs))
        unknown = sorted(set(kwargs) - set(CONFIG_REQUIRED) - set(CONFIG_OPTIONAL))
        if missing or unknown:
            raise TypeError(
                f"Config() missing keywords {missing}, unexpected {unknown}"
            )
        self.kwargs = kwargs


class FakeLanes:
    """Records what the lanes are built with; ``afdep.Lanes`` is keyword-only."""

    def __init__(self, *, group: object, config: FakeConfig, lanes: int) -> None:
        self.group, self.config, self.num_lanes = group, config, lanes

    def __len__(self) -> int:
        return self.num_lanes


class RecordingLane:
    """An afdEP-comm ``Buffer`` stand-in that logs each exchange as it is on
    the wire: ``("D<lane>", rows, bucket, read_host_counts)`` for a dispatch
    (receive) and ``("C<lane>",)`` for a combine (reply), into ``log``, which
    lanes may share to record their interleaving."""

    def __init__(self, index: int, log: list) -> None:
        self.index, self._log, self._rows = index, log, 0

    @property
    def topk_idx_dtype(self) -> Any:
        # Deferred: this fakes module must import on hosts without torch.
        import torch

        return torch.int64

    def source_dispatch(
        self, x, ids, weights, x_scale=None, *, bucket, read_host_counts
    ):
        import torch

        assert ids.dtype == self.topk_idx_dtype and weights.dtype == torch.float32
        self._rows = x.shape[0]
        self._log.append((f"D{self.index}", x.shape[0], bucket, read_host_counts))

    def source_collect(self):
        import torch

        self._log.append((f"C{self.index}",))
        return torch.zeros((self._rows, M2N_HIDDEN_SIZE), dtype=torch.bfloat16)

    def worker_receive(self, *, bucket, read_host_counts):
        self._log.append((f"D{self.index}", 0, bucket, read_host_counts))
        return SimpleNamespace(handle=SimpleNamespace(recv_shape=(0, M2N_HIDDEN_SIZE)))

    def worker_reply(self, rows, receipt):
        assert tuple(rows.shape) == receipt.recv_shape
        self._log.append((f"C{self.index}",))


class RecordingLanes(list):
    """``afdep.Lanes`` of ``RecordingLane``; ``close`` logs ``("lanes_close",)``."""

    def __init__(self, num_lanes: int, log: list) -> None:
        super().__init__(RecordingLane(index, log) for index in range(num_lanes))
        self._log = log

    def close(self) -> None:
        self._log.append(("lanes_close",))


class FakeStore:
    """The key/value semantics of the bootstrap rendezvous ``Store``."""

    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    def check(self, keys):
        return all(key in self.data for key in keys)

    def get(self, key):
        return self.data[key]

    def set(self, key, value):
        self.data[key] = value.encode()

    def compare_set(self, key, expected, desired):
        if self.data.get(key, b"") == expected.encode():
            self.data[key] = desired.encode()
        return self.data[key]


_FAKE_MARKER = "__afd_fake_afdep__"


def install_fake_afdep() -> None:
    """Register the stand-in ``afdep`` unless afdEP is importable."""
    if "afdep" in sys.modules or find_spec("afdep") is not None:
        return
    package = ModuleType("afdep")
    package.Config = FakeConfig  # type: ignore[attr-defined]
    package.Lanes = FakeLanes  # type: ignore[attr-defined]
    # A module without a spec makes a later find_spec("afdep") raise instead of
    # reporting the package as missing.
    package.__spec__ = ModuleSpec("afdep", None)
    setattr(package, _FAKE_MARKER, True)
    sys.modules["afdep"] = package


def uninstall_fake_afdep() -> None:
    """Remove the stand-in again, leaving a real afdEP install untouched.

    A stand-in left in ``sys.modules`` has no ``__spec__``, so a later
    ``find_spec("afdep")`` raises instead of reporting "not installed".
    """
    module = sys.modules.get("afdep")
    if module is not None and getattr(module, _FAKE_MARKER, False):
        sys.modules.pop("afdep", None)
