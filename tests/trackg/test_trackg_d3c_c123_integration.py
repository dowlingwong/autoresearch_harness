"""D.3c C1-C3 integration: controller/verify, caps and diff rules compose."""
from __future__ import annotations

import json

from autoresearch.trackg.campaign_v2_diff import CAMPAIGN_SUMMARY_DECISION, run_v2_diff_campaign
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


def run_integrated(tmp_path, replies, *, worker_run_cap, llm_call_cap, **kwargs):
    calls = []
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat(replies), "fixture"),
        LIMITS, len(replies), enable_v2_diff=True, unisolated_reason="synthetic C1-C3 integration test",
        runner_factory=recording_factory(calls), worker_run_cap=worker_run_cap,
        llm_call_cap=llm_call_cap, **kwargs)
    return entries, calls


def test_a0_duplicate_execution_composes_with_worker_and_call_caps(tmp_path):
    entries, calls = run_integrated(
        tmp_path, [reply(lr("0.1", "0.2")), reply(lr("0.2", "0.1"))],
        worker_run_cap=3, llm_call_cap=2, execute_duplicates=True)

    assert [entry["decision"] for entry in entries] == [
        "baseline", "kept", "discarded", CAMPAIGN_SUMMARY_DECISION]
    assert entries[2]["rule_layer"]["rule"] == "rule_duplicate"
    assert entries[2]["rule_layer"]["action"] == "execute"
    assert entries[2]["runs"][0]["executed"] is True
    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001", "s002"]
    summary = json.loads((tmp_path / "runs" / "campaign_summary.json").read_text())
    assert summary["worker_runs"] == 3 and summary["llm_calls"] == 2
    assert summary["ended_on"] == "worker_runs"


def test_controller_verify_and_caps_compose_with_default_duplicate_skip(tmp_path):
    controller = Controller(e2_actions=("verify", "continue"))
    entries, calls = run_integrated(
        tmp_path, [reply(lr("0.1", "0.2")), reply(lr("0.2", "0.1"))],
        worker_run_cap=7, llm_call_cap=2, controller=controller, keep_rule=KeepRule("keep"),
        verify_seeds=(41, 42))

    assert [entry["decision"] for entry in entries] == [
        "baseline", "kept", "not_run_duplicate", CAMPAIGN_SUMMARY_DECISION]
    assert entries[1]["verify"]["charged_worker_runs"] == 4
    assert entries[1]["verify"]["complete"] is True
    assert entries[2]["rule_layer"]["rule"] == "rule_duplicate"
    assert entries[2]["rule_layer"]["action"] == "skip"
    assert entries[2]["runs"][0]["executed"] is False
    assert len([call for call in calls if "_verify_" in call["run_id"]]) == 4
    summary = json.loads((tmp_path / "runs" / "campaign_summary.json").read_text())
    assert summary["worker_runs"] == 6 and summary["llm_calls"] == 2
    assert summary["ended_on"] == "llm_call_cap"
