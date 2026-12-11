"""Paper B D.3c C3: diff rule layer and A0 duplicate-execution switch."""
from __future__ import annotations

import json

import pytest

from autoresearch.trackg.campaign_v2_diff import V2DiffCampaignError, run_v2_diff_campaign
from autoresearch.trackg.manager_v2_diff import V2DiffManager
from autoresearch.trackg.node_template import TrackGNodeSpec
from autoresearch.trackg.runner import ResourceLimits

from .fixtures import make_node, spec_mapping
from .test_trackg_d3c_c1 import Controller, KeepRule

LIMITS = ResourceLimits(uncapped_reason="synthetic C3 test", measured_run_seconds=10)


def lr(old, new):
    return f"--- a/train.py\n+++ b/train.py\n@@ -8,1 +8,1 @@\n-LEARNING_RATE = {old}\n+LEARNING_RATE = {new}\n"


INERT = '--- a/train.py\n+++ b/train.py\n@@ -8,1 +8,1 @@\n-LEARNING_RATE = 0.1\n+LEARNING_RATE = 0.1\n'
MODE_SLEEP = '--- a/train.py\n+++ b/train.py\n@@ -7,1 +7,1 @@\n-MODE = "ok"\n+MODE = "sleep"\n'


def reply(diff):
    return json.dumps({"rationale": "r", "summary": "s", "objective": "o", "diff": diff})


class Chat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        return self.replies.pop(0), {"prompt_tokens": 1, "completion_tokens": 1}


def spec():
    return TrackGNodeSpec.from_mapping(spec_mapping())


def run(tmp_path, replies, **kwargs):
    return run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(Chat(replies), "fixture"),
        LIMITS, len(replies), enable_v2_diff=True, unisolated_reason="synthetic C3 test", **kwargs)


def test_default_duplicate_skip_records_rule_layer_and_one_line_display(tmp_path):
    entries = run(tmp_path, [reply(lr("0.1", "0.2")), reply(lr("0.2", "0.1"))])
    assert [entry["decision"] for entry in entries] == ["baseline", "kept", "not_run_duplicate"]
    assert entries[2]["rule_layer"] == {
        "rule": "rule_duplicate", "action": "skip", "skip_display": "one_line/v1",
        "duplicate_of": "s000_baseline"}
    assert entries[2]["runs"][0]["executed"] is False


def test_a0_switch_executes_duplicate_and_retains_first_state_registry(tmp_path):
    entries = run(tmp_path, [reply(lr("0.1", "0.2")), reply(lr("0.2", "0.1"))],
                  execute_duplicates=True)
    assert [entry["decision"] for entry in entries] == ["baseline", "kept", "discarded"]
    assert entries[2]["rule_layer"]["rule"] == "rule_duplicate"
    assert entries[2]["rule_layer"]["action"] == "execute"
    assert entries[2]["rule_layer"]["skip_display"] is None
    assert entries[2]["rule_layer"]["duplicate_of"] == "s000_baseline"
    assert entries[2]["runs"][0]["executed"] is True
    assert entries[2]["runs"][0]["diff"]["duplicate_executed"] is True
    assert entries[2]["best_after"] == pytest.approx(0.70)


def test_a0_switch_does_not_execute_inert_diff(tmp_path):
    entries = run(tmp_path, [reply(INERT)], execute_duplicates=True)
    assert entries[1]["decision"] == "not_run_inert"
    assert entries[1]["rule_layer"] == {
        "rule": "rule_noop", "action": "skip", "skip_display": "one_line/v1"}
    assert entries[1]["runs"][0]["executed"] is False


def test_controller_execute_cannot_bypass_default_duplicate_rule(tmp_path):
    entries = run(tmp_path, [reply(lr("0.1", "0.2")), reply(lr("0.2", "0.1"))],
                  controller=Controller(e1_action="execute"), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert entries[2]["decision"] == "not_run_duplicate"
    assert entries[2]["rule_layer"]["action"] == "skip"
    assert entries[2]["control"]["e1"]["action"] == "execute"


def test_a0_duplicate_registry_retains_repeated_timeout_state(tmp_path):
    limits = ResourceLimits(provisional_timeout_seconds=0.1, kill_grace_seconds=0.1,
                            uncapped_reason="synthetic C3 timeout fixture")
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs",
        V2DiffManager(Chat([reply(MODE_SLEEP), reply(MODE_SLEEP)]), "fixture"),
        limits, 2, enable_v2_diff=True, unisolated_reason="synthetic C3 test",
        execute_duplicates=True)
    assert entries[1]["decision"] == "discarded_divergent"
    assert entries[2]["runs"][0]["executed"] is True
    assert entries[2]["rule_layer"]["rule"] == "rule_duplicate"
    assert entries[2]["rule_layer"]["action"] == "execute"
    assert entries[2]["rule_layer"]["duplicate_of"] == "s001_r1"


def test_duplicate_switch_refuses_controller_composition(tmp_path):
    with pytest.raises(V2DiffCampaignError, match="A0 no-controller"):
        run(tmp_path, [reply(lr("0.1", "0.2"))], execute_duplicates=True,
            controller=Controller(), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert not (tmp_path / "runs").exists()


def test_duplicate_switch_requires_a_boolean(tmp_path):
    with pytest.raises(V2DiffCampaignError, match="boolean"):
        run(tmp_path, [reply(lr("0.1", "0.2"))], execute_duplicates=1)
    assert not (tmp_path / "runs").exists()
