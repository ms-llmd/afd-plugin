# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The multi-pod prefill/decode launcher starts one role per pod.

Dry runs (``AFD_DRY_RUN=1``) of the GLM-5.3 FP8 recipes check what each pod
runs: native instances split data parallelism across their pods, prefill
produces KV and decode or Attention consumes it, both recipes share one
prefill, the AFD decode places FFN pods first, the proxy lists the
instance leaders, and the DP4 1P1D and 2P2D baselines run one engine per pod.
One real run (fake servers) checks that the AFD decode stops its servers on
SIGTERM.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from tests.unit.fakes.recipe import RUN_SETTINGS, commands, run

RECIPES = Path(__file__).resolve().parents[3] / "recipe" / "gpu"
STAGE = "glm_5_3/prefill_decode_disaggregation"
NATIVE = RECIPES / "baseline" / STAGE / "multipod_pd_fp8.sh"
AFD = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "multipod_pd_afd_fp8.sh"
NATIVE_MTP = RECIPES / "baseline" / STAGE / "multipod_pd_mtp_fp8.sh"
AFD_MTP = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "multipod_pd_afd_mtp_fp8.sh"
AFD_2P = RECIPES / "DeepEPM2NAFDConnector" / STAGE / "multipod_2p_afd_mtp_fp8.sh"
DP4_1P1D = RECIPES / "baseline" / STAGE / "1p1d_dp4tp1.sh"
DP4_2P2D = RECIPES / "baseline" / STAGE / "2p2d_dp4tp1.sh"
SPECULATIVE = "--speculative-config"

POD = {"LEADER_HOST": "lead", "NIXL_HOST": "10.0.0.5"}
AFD_POD = {"NIXL_HOST": "10.0.0.5", "FFN_HEAD_HOST": "ffn0", "ATTN_HEAD_HOST": "attn0"}

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _mtp(tokens: int) -> str:
    # The dry run prints the JSON shell-quoted (printf %q).
    return f'\\{{\\"method\\":\\"mtp\\"\\,\\"num_speculative_tokens\\":{tokens}\\}}'


@pytest.mark.parametrize(
    ("hw", "pod", "expected", "absent"),
    [
        (
            "gb200",
            "0",
            (
                "--data-parallel-size 8 --data-parallel-size-local 4 "
                "--data-parallel-address lead --data-parallel-rpc-port 13365 "
            ),
            "--headless",
        ),
        ("gb200", "1", "--headless --data-parallel-start-rank 4 ", None),
        ("h100", "3", "--data-parallel-size 32 --data-parallel-size-local 8 ", None),
        ("h100", "3", "--headless --data-parallel-start-rank 24 ", None),
    ],
)
def test_native_instance_pods_split_data_parallelism(
    hw: str, pod: str, expected: str, absent: str | None
) -> None:
    command = commands(NATIVE, ROLE="prefill", HW=hw, POD_INDEX=pod, **POD)[
        "prefill.log"
    ]

    assert expected in command
    assert absent is None or absent not in command


@pytest.mark.parametrize(
    ("role", "port", "kv_role", "mode"),
    [
        ("prefill", "18301", "kv_producer", "--enforce-eager "),
        ("decode", "18303", "kv_consumer", "FULL_DECODE_ONLY"),
    ],
)
def test_native_roles_move_kv_from_prefill_to_decode(
    role: str, port: str, kv_role: str, mode: str
) -> None:
    command = commands(NATIVE, ROLE=role, **POD)[f"{role}.log"]

    # The dry run prints the JSON shell-quoted (printf %q).
    assert f'\\"kv_role\\":\\ \\"{kv_role}\\"' in command
    assert f"--port {port} " in command
    assert mode in command
    assert "VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.5 " in command
    assert "--served-model-name glm-5.3 " in command


@pytest.mark.parametrize("hw", ["gb200", "h100"])
@pytest.mark.parametrize("pod", ["0", "1"])
def test_native_and_afd_recipes_run_the_same_prefill(hw: str, pod: str) -> None:
    env = {"ROLE": "prefill", "HW": hw, "POD_INDEX": pod, **POD}

    assert commands(NATIVE, **env) == commands(AFD, **env)


@pytest.mark.parametrize(
    ("hw", "pod", "log"),
    [
        ("gb200", "0", "ffn.log"),
        ("gb200", "3", "attn.log"),
        ("h100", "1", "ffn.log"),
        ("h100", "2", "attn.log"),
    ],
)
def test_afd_decode_runs_ffn_pods_first_and_attention_after(
    hw: str, pod: str, log: str
) -> None:
    assert list(commands(AFD, ROLE="afd", HW=hw, POD_INDEX=pod, **AFD_POD)) == [log]


def test_afd_decode_gives_kv_and_the_served_name_to_attention_only() -> None:
    ffn = commands(AFD, ROLE="afd", POD_INDEX="0", **AFD_POD)["ffn.log"]
    attention = commands(AFD, ROLE="afd", POD_INDEX="2", **AFD_POD)["attn.log"]

    assert '\\"kv_role\\":\\"kv_consumer\\"' in attention
    assert "--served-model-name glm-5.3 " in attention
    assert "--port 18000" in attention
    assert "--kv-transfer-config" not in ffn
    assert "--served-model-name" not in ffn
    assert "--moe-backend deep_gemm " in ffn
    for command in (ffn, attention):
        assert "DeepEPM2NAFDConnector" in command
        assert '"num_attention_ranks": 8, "num_ffn_ranks": 8' in command


def test_afd_dbo_splits_decode_steps_only() -> None:
    attention = commands(AFD, ROLE="afd", POD_INDEX="2", DBO="1", **AFD_POD)["attn.log"]

    assert "--enable-dbo --dbo-decode-token-threshold 2 " in attention
    assert "--dbo-prefill-token-threshold 4097" in attention


@pytest.mark.parametrize("hw", ["gb200", "h100"])
@pytest.mark.parametrize("pod", ["0", "1"])
def test_mtp_recipes_run_the_same_prefill_with_a_one_token_draft(
    hw: str, pod: str
) -> None:
    env = {"ROLE": "prefill", "HW": hw, "POD_INDEX": pod, **POD}
    native = commands(NATIVE_MTP, **env)

    assert native == commands(AFD_MTP, **env)
    assert f"{SPECULATIVE} {_mtp(1)} " in native["prefill.log"]


def test_recipes_without_mtp_draft_nothing() -> None:
    for recipe, env, log in (
        (NATIVE, {"ROLE": "prefill", **POD}, "prefill.log"),
        (NATIVE, {"ROLE": "decode", **POD}, "decode.log"),
        (AFD, {"ROLE": "afd", "POD_INDEX": "2", **AFD_POD}, "attn.log"),
    ):
        assert SPECULATIVE not in commands(recipe, **env)[log]


def test_native_mtp_decode_drafts_three_tokens_on_its_graphs() -> None:
    decode = commands(NATIVE_MTP, ROLE="decode", **POD)["decode.log"]

    assert f"{SPECULATIVE} {_mtp(3)} " in decode
    assert "--max-num-seqs 16 " in decode
    assert "--max-cudagraph-capture-size 64 " in decode
    assert "\\[4\\,8\\,16\\,32\\,64\\]" in decode


def test_afd_mtp_drafts_on_attention_only() -> None:
    ffn = commands(AFD_MTP, ROLE="afd", POD_INDEX="0", **AFD_POD)["ffn.log"]
    attention = commands(AFD_MTP, ROLE="afd", POD_INDEX="2", **AFD_POD)["attn.log"]

    assert f"{SPECULATIVE}={_mtp(3)} " in attention
    assert "--max-num-seqs 64 " in attention
    assert "--max-cudagraph-capture-size 256 " in attention
    assert "\\[4\\,8\\,16\\,32\\,64\\,96\\,128\\,192\\,256\\]" in attention
    assert SPECULATIVE not in ffn


def test_mtp_depths_follow_their_settings() -> None:
    env = {"NUM_SPECULATIVE_TOKENS": "2", "NUM_SPECULATIVE_TOKENS_PREFILL": "2"}
    prefill = commands(AFD_MTP, ROLE="prefill", **POD, **env)["prefill.log"]
    attention = commands(AFD_MTP, ROLE="afd", POD_INDEX="2", **AFD_POD, **env)[
        "attn.log"
    ]

    assert f"{SPECULATIVE} {_mtp(2)} " in prefill
    assert f"{SPECULATIVE}={_mtp(2)} " in attention


@pytest.mark.parametrize(
    ("hw", "ranks"),
    [
        ("gb200", '"num_attention_ranks": 4, "num_ffn_ranks": 4'),
        ("h100", '"num_attention_ranks": 8, "num_ffn_ranks": 8'),
    ],
)
def test_two_prefill_afd_decodes_on_one_ffn_and_one_attention_pod(
    hw: str, ranks: str
) -> None:
    ffn = commands(AFD_2P, ROLE="afd", HW=hw, POD_INDEX="0", **AFD_POD)
    attention = commands(AFD_2P, ROLE="afd", HW=hw, POD_INDEX="1", **AFD_POD)[
        "attn.log"
    ]

    assert list(ffn) == ["ffn.log"]
    assert ranks in attention
    assert f"{SPECULATIVE}={_mtp(3)} " in attention
    assert SPECULATIVE not in ffn["ffn.log"]


@pytest.mark.parametrize("pod", ["0", "1"])
def test_two_prefill_afd_runs_the_native_mtp_prefill(pod: str) -> None:
    env = {"ROLE": "prefill", "POD_INDEX": pod, **POD}

    assert commands(AFD_2P, **env) == commands(NATIVE_MTP, **env)


def test_two_prefill_afd_proxy_needs_both_prefill_leaders() -> None:
    command = commands(
        AFD_2P, ROLE="proxy", PREFILL_HOSTS="p0 p1", DECODE_HOSTS="attn0"
    )["proxy.log"]
    result = run(AFD_2P, ROLE="proxy", PREFILL_HOSTS="p0", DECODE_HOSTS="attn0")

    assert "--prefiller-hosts p0 p1 --prefiller-ports 18301 18301 " in command
    assert "--decoder-hosts attn0 --decoder-ports 18000" in command
    assert result.returncode != 0
    assert "PREFILL_HOSTS must list the 2 prefill instance leaders" in result.stderr


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("pod", ["0", "2"], ids=["ffn", "attention"])
def test_afd_decode_stops_its_servers_on_sigterm(tmp_path: Path, pod: str) -> None:
    # A pod restart sends SIGTERM to the launcher only; servers it leaves
    # running keep the GPUs and the KV peers' NIXL buffers.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pids = tmp_path / "pids"
    for name in ("vllm", "torchrun"):
        fake = bin_dir / name
        fake.write_text('#!/bin/sh\necho $$ >> "$FAKE_PIDS"\nexec sleep 300\n')
        fake.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key not in RUN_SETTINGS}
    env.pop("AFD_DRY_RUN", None)
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        FAKE_PIDS=str(pids),
        MODEL_PATH="/models/m",
        ROLE="afd",
        POD_INDEX=pod,
        **AFD_POD,
    )
    launcher = subprocess.Popen(
        ["bash", str(AFD)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not (pids.exists() and pids.read_text().split()):
            assert launcher.poll() is None, launcher.communicate()[1]
            assert time.monotonic() < deadline, "the server never started"
            time.sleep(0.05)
        servers = [int(pid) for pid in pids.read_text().split()]

        launcher.send_signal(signal.SIGTERM)
        launcher.wait(timeout=10)

        deadline = time.monotonic() + 5
        while any(_alive(pid) for pid in servers) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not [pid for pid in servers if _alive(pid)]
    finally:
        launcher.kill()
        for pid in pids.read_text().split() if pids.exists() else ():
            if _alive(int(pid)):
                os.kill(int(pid), signal.SIGKILL)


@pytest.mark.parametrize(
    ("recipe", "decoders", "ports"),
    [
        (NATIVE, "d0 d1", "--decoder-ports 18303 18303"),
        (AFD, "attn0", "--decoder-ports 18000"),
        (NATIVE, "d0 d1:9000", "--decoder-ports 18303 9000"),
    ],
)
def test_proxy_lists_every_instance_leader(
    recipe: Path, decoders: str, ports: str
) -> None:
    command = commands(
        recipe, ROLE="proxy", PREFILL_HOSTS="p0 p1", DECODE_HOSTS=decoders
    )["proxy.log"]

    assert "--prefiller-hosts p0 p1 --prefiller-ports 18301 18301 " in command
    assert f"--decoder-hosts {decoders.replace(':9000', '')} {ports}" in command
    assert "--port 18305 " in command


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"ROLE": "afd", **POD}, "ROLE must be one of: prefill decode proxy"),
        ({"ROLE": "decode", "NIXL_HOST": "10.0.0.5"}, "needs LEADER_HOST"),
        (
            {"ROLE": "decode", "LEADER_HOST": "lead", "NIXL_HOST": "127.0.0.1"},
            "cannot reach it",
        ),
        ({"ROLE": "prefill", "POD_INDEX": "2", **POD}, "outside an instance of 2 pods"),
        ({"ROLE": "prefill", "HW": "a100", **POD}, "HW must be gb200 or h100"),
    ],
)
def test_native_recipe_rejects_a_pod_it_cannot_place(
    env: dict[str, str], message: str
) -> None:
    result = run(NATIVE, **env)

    assert result.returncode != 0
    assert message in result.stderr


@pytest.mark.parametrize("recipe", [DP4_1P1D, DP4_2P2D], ids=["1p1d", "2p2d"])
@pytest.mark.parametrize(
    ("role", "port", "kv_role", "settings"),
    [
        (
            "prefill",
            "18301",
            "kv_producer",
            "--enforce-eager --max-num-seqs 64 --max-num-batched-tokens 32768 "
            "--gpu-memory-utilization 0.88 ",
        ),
        (
            "decode",
            "18303",
            "kv_consumer",
            "--max-num-seqs 32 --gpu-memory-utilization 0.9 "
            "--max-cudagraph-capture-size 8 ",
        ),
    ],
)
def test_dp4_baseline_runs_one_engine_per_pod(
    recipe: Path, role: str, port: str, kv_role: str, settings: str
) -> None:
    """Each instance is one DP4 x TP1 engine on its pod's 4 GPUs: no headless
    peers, so no leader address."""
    command = commands(recipe, ROLE=role, NIXL_HOST="10.0.0.5")[f"{role}.log"]

    assert command.startswith("env CUDA_VISIBLE_DEVICES=0\\,1\\,2\\,3 ")
    assert "--tensor-parallel-size 1 --data-parallel-size 4 " in command
    assert "--data-parallel-address" not in command
    assert "--headless" not in command
    engine = "--max-model-len 1048576 --moe-backend deep_gemm --enable-prefix-caching "
    assert engine in command
    assert settings in command
    assert f'\\"kv_role\\":\\ \\"{kv_role}\\"' in command
    assert f"--port {port} " in command
    assert SPECULATIVE not in command


def test_dp4_baseline_mtp_drafts_one_prefill_and_three_decode_tokens() -> None:
    env = {"ENABLE_MTP": "1", "NIXL_HOST": "10.0.0.5"}
    prefill = commands(DP4_2P2D, ROLE="prefill", **env)["prefill.log"]
    decode = commands(DP4_2P2D, ROLE="decode", **env)["decode.log"]

    assert f"{SPECULATIVE} {_mtp(1)} " in prefill
    assert f"{SPECULATIVE} {_mtp(3)} " in decode
    # The 8-request graph carries 1 + 3 tokens per request.
    assert "--max-cudagraph-capture-size 32 " in decode
    assert "\\[32\\]" in decode


@pytest.mark.parametrize(
    ("recipe", "prefill", "decode"),
    [(DP4_1P1D, "p0", "d0"), (DP4_2P2D, "p0 p1", "d0 d1")],
    ids=["1p1d", "2p2d"],
)
def test_dp4_baseline_proxy_takes_its_instance_leaders(
    recipe: Path, prefill: str, decode: str
) -> None:
    command = commands(
        recipe, ROLE="proxy", PREFILL_HOSTS=prefill, DECODE_HOSTS=decode
    )["proxy.log"]

    assert f"--prefiller-hosts {prefill} " in command
    assert f"--decoder-hosts {decode} " in command


@pytest.mark.parametrize(
    ("recipe", "env", "message"),
    [
        (
            DP4_2P2D,
            {"PREFILL_HOSTS": "p0", "DECODE_HOSTS": "d0 d1"},
            "PREFILL_HOSTS must list the 2 prefill instance leaders",
        ),
        (
            DP4_2P2D,
            {"PREFILL_HOSTS": "p0 p1", "DECODE_HOSTS": "d0"},
            "DECODE_HOSTS must list the 2 decode instance leaders",
        ),
        (
            DP4_1P1D,
            {"PREFILL_HOSTS": "p0 p1", "DECODE_HOSTS": "d0"},
            "PREFILL_HOSTS must list the 1 prefill instance leaders",
        ),
    ],
)
def test_dp4_baseline_proxy_rejects_a_wrong_instance_count(
    recipe: Path, env: dict[str, str], message: str
) -> None:
    result = run(recipe, ROLE="proxy", **env)

    assert result.returncode != 0
    assert message in result.stderr
