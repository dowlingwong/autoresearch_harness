"""Paper B D.3c per-call verify-seed provider (synthetic only)."""
from __future__ import annotations

import json

import pytest

from autoresearch.trackg import controller_v2_diff as d3c
from autoresearch.trackg.campaign_v2_diff import V2DiffCampaignError, run_v2_diff_campaign
from autoresearch.trackg.manager_v2_diff import V2DiffManager

from .fixtures import make_node
from .test_trackg_d3c_c1 import (
    LIMITS,
    Controller,
    KeepRule,
    ScriptedChat,
    lr,
    recording_factory,
    reply,
    spec,
)


class VerifyAtSteps:
    """Verify only at the declared proposer-call indices."""

    def __init__(self, steps):
        self.steps = set(steps)
        self.e1_contexts = []
        self.e2_contexts = []

    def decide_e1(self, context):
        self.e1_contexts.append(context)
        return d3c.D3CDecision(
            "execute", 1, llm_calls=0, forecast={"source": "synthetic"},
            controller_version="synthetic-per-call/v1", input_hash=context.input_hash())

    def decide_e2(self, context):
        self.e2_contexts.append(context)
        action = "verify" if context.verify is None and context.e1.step in self.steps else "continue"
        return d3c.D3CDecision(
            action, 4 if action == "verify" else 0,
            controller_version="synthetic-per-call/v1", input_hash=context.input_hash())


def _run(tmp_path, *, replies, controller, keep_rule, provider=None, static_seeds=None,
         calls=None, train_seed=71013, worker_run_cap=100, llm_call_cap=80, budget=80):
    calls = [] if calls is None else calls
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat(replies), "fixture"),
        LIMITS, budget, enable_v2_diff=True, unisolated_reason="synthetic per-call test",
        runner_factory=recording_factory(calls), controller=controller, keep_rule=keep_rule,
        verify_seeds=static_seeds, verify_seed_provider=provider,
        train_seed=train_seed, split_seed=train_seed,
        worker_run_cap=worker_run_cap, llm_call_cap=llm_call_cap)
    return entries, calls


def _replies(count):
    return [reply(lr("0.1", f"0.{step:02d}"), f"synthetic-{step}") for step in range(1, count + 1)]


def test_provider_pairs_at_calls_1_2_79_80_are_fresh_and_recorded(tmp_path):
    provider_calls = []

    def provider(instance_seed, call_index):
        provider_calls.append((instance_seed, call_index))
        return [1001 + 2 * (call_index - 1), 1002 + 2 * (call_index - 1)]

    controller = VerifyAtSteps((1, 2, 79, 80))
    entries, calls = _run(tmp_path, replies=_replies(80), controller=controller,
                          keep_rule=KeepRule("discard"), provider=provider)
    verified = [entry for entry in entries if entry.get("verify") is not None]

    assert provider_calls == [(71013, 1), (71013, 2), (71013, 79), (71013, 80)]
    assert [entry["step"] for entry in verified] == [1, 2, 79, 80]
    assert [entry["verify"]["seeds"] for entry in verified] == [
        [1001, 1002], [1003, 1004], [1157, 1158], [1159, 1160]]
    assert all(entry["verify"]["charged_worker_runs"] == 4 for entry in verified)
    assert all(set(entry["verify"]) == {"schema", "r", "seeds", "planned_runs", "runs", "pairs",
                                        "charged_worker_runs", "complete"} for entry in verified)
    for entry in verified:
        assert [run["verify_seed"] for run in entry["verify"]["runs"]] == [
            entry["verify"]["seeds"][0], entry["verify"]["seeds"][0],
            entry["verify"]["seeds"][1], entry["verify"]["seeds"][1]]
    assert len([call for call in calls if "_verify_" in call["run_id"]]) == 16


def test_provider_call_index_counts_invalid_proposals(tmp_path):
    provider_calls = []

    def provider(instance_seed, call_index):
        provider_calls.append((instance_seed, call_index))
        return [41, 42]

    entries, _ = _run(tmp_path, replies=["not-json", reply(lr("0.1", "0.2"))],
                      controller=VerifyAtSteps((2,)), keep_rule=KeepRule("keep"), provider=provider,
                      worker_run_cap=None, llm_call_cap=None, budget=2)

    assert entries[1]["decision"] == "invalid_proposal"
    assert provider_calls == [(71013, 2)]
    assert entries[2]["step"] == 2 and entries[2]["verify"]["seeds"] == [41, 42]


def test_static_path_keeps_the_original_verify_record_shape(tmp_path):
    controller = Controller(e2_actions=("verify", "continue"), llm_calls=2)
    entries, _ = _run(tmp_path, replies=[reply(lr("0.1", "0.2"))], controller=controller,
                      keep_rule=KeepRule("discard"), static_seeds=(41, 42),
                      worker_run_cap=None, llm_call_cap=None, budget=1)
    verify = entries[1]["verify"]

    assert verify["seeds"] == [41, 42]
    assert set(verify) == {"schema", "r", "seeds", "planned_runs", "runs", "pairs",
                           "charged_worker_runs", "complete"}


@pytest.mark.parametrize("bad_pair", [None, [1], [1, 1], [2, 1], [True, 2], [-1, 2], [1, "2"]])
def test_provider_rejects_malformed_pairs_before_verify_runs(tmp_path, bad_pair):
    calls = []
    controller = Controller(e2_actions=("verify", "continue"), llm_calls=2)

    with pytest.raises(d3c.D3CContractError):
        _run(tmp_path, replies=[reply(lr("0.1", "0.2"))], controller=controller,
             keep_rule=KeepRule("discard"), provider=lambda _seed, _call: bad_pair,
             calls=calls, worker_run_cap=None, llm_call_cap=None, budget=1)

    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]


def test_provider_exception_records_one_stop_before_verify_runs(tmp_path):
    calls = []

    def provider(_instance_seed, _call_index):
        raise RuntimeError("synthetic provider failure")

    with pytest.raises(d3c.D3CContractError, match="verify seed provider failed"):
        _run(tmp_path, replies=[reply(lr("0.1", "0.2"))], controller=VerifyAtSteps((1,)),
             keep_rule=KeepRule("discard"), provider=provider, calls=calls,
             worker_run_cap=None, llm_call_cap=None, budget=1)

    ledger = [json.loads(line) for line in
              (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    stopped = [entry for entry in ledger if entry["decision"] == "stop_verify_worker_error"]
    assert len(stopped) == 1
    assert "verify seed provider failed" in stopped[0]["error"]
    assert not any("_verify_" in call["run_id"] for call in calls)


def test_provider_rejects_seed_reuse_on_the_second_verify(tmp_path):
    calls = []
    controller = VerifyAtSteps((1, 2))
    provider_calls = []

    def provider(instance_seed, call_index):
        provider_calls.append((instance_seed, call_index))
        return [41, 42]

    with pytest.raises(d3c.D3CContractError, match="reused a prior call's seed"):
        _run(tmp_path, replies=_replies(2), controller=controller, keep_rule=KeepRule("discard"),
             provider=provider, calls=calls, worker_run_cap=None, llm_call_cap=None, budget=2)

    assert provider_calls == [(71013, 1), (71013, 2)]
    assert len([call for call in calls if "_verify_" in call["run_id"]]) == 4


def test_provider_is_not_called_when_verify_is_unfundable(tmp_path):
    provider_calls = []
    controller = VerifyAtSteps((1,))
    entries, calls = _run(
        tmp_path, replies=[reply(lr("0.1", "0.2"))], controller=controller,
        keep_rule=KeepRule("discard"), provider=lambda seed, call: provider_calls.append((seed, call)) or [41, 42],
        worker_run_cap=2, llm_call_cap=1, budget=1)

    assert provider_calls == []
    assert [entry["decision"] for entry in entries] == ["baseline", "worker_runs", "campaign_summary"]
    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]


def test_provider_requires_controller_instance_seed_and_no_static_pair(tmp_path):
    base = dict(spec=spec(), node_dir=make_node(tmp_path), runs_root=tmp_path / "runs",
                manager=V2DiffManager(ScriptedChat([]), "fixture"), limits=LIMITS, budget=1,
                enable_v2_diff=True, unisolated_reason="synthetic per-call validation")
    with pytest.raises(V2DiffCampaignError, match="requires the D.3c controller path"):
        run_v2_diff_campaign(**base, verify_seed_provider=lambda _seed, _call: [41, 42])
    with pytest.raises(V2DiffCampaignError, match="callable"):
        run_v2_diff_campaign(**base, controller=Controller(), keep_rule=KeepRule(),
                             verify_seed_provider=42, train_seed=71013)
    with pytest.raises(V2DiffCampaignError, match="mutually exclusive"):
        run_v2_diff_campaign(**base, controller=Controller(), keep_rule=KeepRule(),
                             verify_seeds=(41, 42), verify_seed_provider=lambda _seed, _call: [41, 42],
                             train_seed=71013)
    with pytest.raises(V2DiffCampaignError, match="train_seed"):
        run_v2_diff_campaign(**base, controller=Controller(), keep_rule=KeepRule(),
                             verify_seed_provider=lambda _seed, _call: [41, 42])
