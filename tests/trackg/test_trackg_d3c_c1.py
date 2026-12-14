"""Paper B D.3c C1: injectable E1/E2, keep rule and r=2 verify (synthetic only)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.trackg import controller_v2_diff as d3c
from autoresearch.trackg.campaign_v2_diff import V2DiffCampaignError, run_v2_diff_campaign
from autoresearch.trackg.manager_v2_diff import V2DiffManager
from autoresearch.trackg.node_template import TrackGNodeSpec
from autoresearch.trackg.outcome import OK, RunOutcome
from autoresearch.trackg.runner import ResourceLimits, RunnerError, WorkingCopyRunner

from .fixtures import make_node, spec_mapping

ROOT = Path(__file__).resolve().parents[2]
LIMITS = ResourceLimits(uncapped_reason="synthetic C1 test", measured_run_seconds=10)
FORECAST = {"mu": 0.12, "tau": 0.03, "sigma": 0.01, "source": "synthetic"}


def lr(old, new):
    return f"--- a/train.py\n+++ b/train.py\n@@ -8,1 +8,1 @@\n-LEARNING_RATE = {old}\n+LEARNING_RATE = {new}\n"


def reply(diff, summary="synthetic"):
    return json.dumps({"rationale": "r", "summary": summary, "objective": "o", "diff": diff})


class ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        return self.replies.pop(0), {"prompt_tokens": 1, "completion_tokens": 1}


def spec():
    return TrackGNodeSpec.from_mapping(spec_mapping())


class Controller:
    def __init__(self, *, e1_action="execute", e2_actions=("continue",), llm_calls=0, events=None):
        self.e1_action = e1_action
        self.e2_actions = tuple(e2_actions)
        self.llm_calls = llm_calls
        self.e1_contexts = []
        self.e2_contexts = []
        self.e1_decisions = []
        self.e2_decisions = []
        self.events = events

    def decide_e1(self, context):
        self.e1_contexts.append(context)
        if self.events is not None:
            self.events.append("E1")
        decision = d3c.D3CDecision(self.e1_action, 1 if self.e1_action == "execute" else 0,
                                   llm_calls=self.llm_calls, forecast=FORECAST,
                                   controller_version="synthetic-controller/v1", input_hash=context.input_hash())
        self.e1_decisions.append(decision)
        return decision

    def decide_e2(self, context):
        self.e2_contexts.append(context)
        if self.events is not None:
            self.events.append("E2")
        index = min(len(self.e2_contexts) - 1, len(self.e2_actions) - 1)
        action = self.e2_actions[index]
        decision = d3c.D3CDecision(action, 4 if action == "verify" else 0,
                                   controller_version="synthetic-controller/v1", input_hash=context.input_hash())
        self.e2_decisions.append(decision)
        return decision


class KeepRule:
    def __init__(self, action="keep", events=None):
        self.action = action
        self.contexts = []
        self.events = events

    def decide(self, context):
        self.contexts.append(context)
        if self.events is not None:
            self.events.append("keep")
        return d3c.D3CDecision(self.action, 0, controller_version="synthetic-keep/v1",
                               input_hash=context.input_hash())


def recording_factory(calls, *, infra_verify=False):
    class RecordingRunner(WorkingCopyRunner):
        def run(self, run_id, limits, **kwargs):
            calls.append({"run_id": run_id, **kwargs})
            result = super().run(run_id, limits, **kwargs)
            if infra_verify and "_verify_" in run_id and result.outcome is not None and result.outcome.kind == OK:
                result.outcome = RunOutcome.infrastructure_failure("killed", signal=9)
                result.record["outcome"] = result.outcome.to_dict()
            return result

    return RecordingRunner


def run_campaign(tmp_path, chat, *, calls=None, controller=None, keep_rule=None, verify_seeds=None,
                 data_manifest_sha256=None):
    return run_v2_diff_campaign(spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(chat, "fixture"),
                                LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
                                runner_factory=recording_factory(calls if calls is not None else []),
                                controller=controller, keep_rule=keep_rule, verify_seeds=verify_seeds,
                                data_manifest_sha256=data_manifest_sha256)


def test_apply_check_e1_execution_e2_order_and_forecast_overrides_strictly_better(tmp_path, monkeypatch):
    events, calls = [], []
    controller, keep = Controller(events=events), KeepRule(events=events)
    real_prepare = d3c.prepare_e1

    def watched_prepare(**kwargs):
        context = real_prepare(**kwargs)
        events.append("apply-check")
        return context

    def watched_factory(*args, **kwargs):
        class OrderedRunner(WorkingCopyRunner):
            def run(self, run_id, limits, **run_kwargs):
                if run_id == "s001":
                    events.append("execution")
                return super().run(run_id, limits, **run_kwargs)

        return OrderedRunner(*args, **kwargs)

    monkeypatch.setattr(d3c, "prepare_e1", watched_prepare)
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.05"))]), "fixture"),
        LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test", runner_factory=watched_factory,
        controller=controller, keep_rule=keep, verify_seeds=(41, 42))

    assert events == ["apply-check", "E1", "execution", "E2", "keep"]
    assert [entry["decision"] for entry in entries] == ["baseline", "kept"]
    assert entries[1]["best_after"] == pytest.approx(0.55)  # worse than 0.60: injected keep rule wins
    e1 = controller.e1_contexts[0]
    assert e1.step == 1 and e1.history == () and e1.best == pytest.approx(0.60)
    assert e1.incumbent_path.is_dir() and e1.candidate_path.is_dir()
    assert e1.diff_application["status"] == "applied"
    assert e1.diff_application["provenance"]["code_state_sha256"]
    assert e1.budget.proposal_cap == e1.budget.trial_cap == 1
    assert e1.budget.proposal_calls_used == e1.budget.trials_used == 1
    assert e1.budget.proposal_calls_remaining == e1.budget.trials_remaining == 0
    assert e1.budget.worker_runs_used == 1 and e1.budget.worker_run_cap is None
    assert e1.budget.llm_calls_used == 1 and e1.budget.llm_call_cap is None
    e2 = controller.e2_contexts[0]
    assert e2.e1 is not e1 and e2.e1.input_hash() == e1.input_hash()
    assert e2.e1_decision is not controller.e1_decisions[0]
    assert e2.e1_decision.payload_hash() == controller.e1_decisions[0].payload_hash()
    assert e2.forecast == FORECAST and e2.provisional_outcome["value"] == pytest.approx(0.55)
    assert e2.provisional_run["executed"] is True and e2.delta_vs_best == pytest.approx(-0.05)
    assert e2.budget.worker_runs_used == 2
    assert keep.contexts[0] is not e2 and keep.contexts[0].input_hash() == e2.input_hash()
    assert keep.contexts[0].forecast == FORECAST
    assert entries[1]["control"]["keep"]["action"] == "keep"


def test_e1_skip_costs_manager_call_and_runs_no_worker(tmp_path):
    calls, raw_reply = [], reply(lr("0.1", "0.2"))
    chat = ScriptedChat([raw_reply])
    controller = Controller(e1_action="skip")
    entries = run_campaign(tmp_path, chat, calls=calls, controller=controller, keep_rule=KeepRule(), verify_seeds=(41, 42))

    assert [entry["decision"] for entry in entries] == ["baseline", "skipped"]
    assert [call["run_id"] for call in calls] == ["s000_baseline"]
    assert entries[1]["manager_call"]["raw_reply"] == raw_reply
    assert entries[1]["runs"] == [] and entries[1]["best_after"] == pytest.approx(0.60)
    assert entries[1]["control"]["e1"]["action"] == "skip"
    assert entries[1]["control"]["e1"]["worker_runs"] == 0
    assert controller.e1_contexts[0].budget.llm_calls_used == 1
    assert controller.e1_contexts[0].budget.worker_runs_used == 1
    assert len(chat.payloads) == 1
    assert not (tmp_path / "runs" / "s001").exists()
    assert (tmp_path / "runs" / "s001_e1" / "candidate").is_dir()  # uncharged apply-check evidence only
    assert (tmp_path / "runs" / "s001_e1" / "incumbent").is_dir()


def test_verify_runs_exactly_four_charged_candidate_incumbent_pairs_on_declared_seeds(tmp_path):
    calls = []
    controller, keep = Controller(e2_actions=("verify", "continue"), llm_calls=2), KeepRule("discard")
    entries = run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                           controller=controller, keep_rule=keep, verify_seeds=(41, 42))

    assert [entry["decision"] for entry in entries] == ["baseline", "discarded"]
    assert entries[1]["best_after"] == pytest.approx(0.60)
    assert len(calls) == 6  # baseline + provisional candidate + exactly four verify runs
    verify_calls = [call for call in calls if "_verify_" in call["run_id"]]
    assert [call["run_id"] for call in verify_calls] == [
        "s001_verify_c1", "s001_verify_i1", "s001_verify_c2", "s001_verify_i2"]
    for index, seed in enumerate((41, 42)):
        candidate, incumbent = verify_calls[2 * index:2 * index + 2]
        assert candidate["train_seed"] == candidate["split_seed"] == seed
        assert incumbent["train_seed"] == incumbent["split_seed"] == seed
        assert candidate["diff_text"] is not None and incumbent["diff_text"] is None
        assert candidate["evaluated"] is None and incumbent["evaluated"] is None
        assert candidate["keep_code_snapshot"] is False and incumbent["keep_code_snapshot"] is False
    verify = entries[1]["verify"]
    assert verify["r"] == 2 and verify["seeds"] == [41, 42]
    assert verify["charged_worker_runs"] == 4 and verify["complete"] is True
    assert [run["run_id"] for run in verify["planned_runs"]] == [call["run_id"] for call in verify_calls]
    assert [(run["verify_role"], run["verify_pair"], run["verify_seed"]) for run in verify["runs"]] == [
        ("candidate", 1, 41), ("incumbent", 1, 41), ("candidate", 2, 42), ("incumbent", 2, 42)]
    assert all(run["executed"] is True and run["charged_worker_run"] is True for run in verify["runs"])
    assert [(pair["candidate_value"], pair["incumbent_value"], pair["delta"]) for pair in verify["pairs"]] == [
        (pytest.approx(0.70), pytest.approx(0.60), pytest.approx(0.10)),
        (pytest.approx(0.70), pytest.approx(0.60), pytest.approx(0.10))]
    assert len(entries[1]["runs"]) == 1  # verify records are distinct from the provisional run list
    assert len(controller.e2_contexts) == 2
    assert controller.e2_contexts[0].verify is None and controller.e2_contexts[0].budget.worker_runs_used == 2
    assert controller.e2_contexts[0].budget.llm_calls_used == 3  # manager + two charged E1 controller calls
    assert entries[1]["control"]["e1"]["llm_calls"] == 2
    assert controller.e2_contexts[1].verify is not None and controller.e2_contexts[1].budget.worker_runs_used == 6
    assert keep.contexts[0].verify is not None and keep.contexts[0].forecast == FORECAST


def test_verify_infrastructure_loss_preserves_scene_and_stops_without_rerun(tmp_path):
    calls = []
    controller = Controller(e2_actions=("verify", "continue"))
    with pytest.raises(V2DiffCampaignError, match="stop_verify_infrastructure"):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
            LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
            runner_factory=recording_factory(calls, infra_verify=True), controller=controller,
            keep_rule=KeepRule(), verify_seeds=(41, 42))

    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001", "s001_verify_c1"]
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    assert [entry["decision"] for entry in ledger] == ["baseline", "stop_verify_infrastructure"]
    stopped = ledger[-1]
    for key in ("manager_call", "proposal", "diff_recount", "e1_candidate_path", "e1_incumbent_snapshot_path",
                "e1_incumbent_tree_sha256", "e1_candidate_tree_sha256", "diff_application", "final_outcome",
                "control", "budget"):
        assert key in stopped, key
    assert stopped["manager_call"]["raw_reply"] and stopped["proposal"]["diff"]
    assert stopped["diff_recount"]["rule"] == "trackg_diff_recount/v1"
    assert stopped["control"]["e1"]["forecast"] == FORECAST
    assert stopped["control"]["e1"]["payload_hash"]
    assert stopped["control"]["e2"][-1]["action"] == "verify"
    assert stopped["budget"]["worker_runs_used"] == 3  # baseline + provisional + first verify attempt
    verify = stopped["verify"]
    assert verify["charged_worker_runs"] == 1 and len(verify["runs"]) == 1
    assert len(verify["planned_runs"]) == 4 and verify["complete"] is False
    assert verify["stop_reason"] == "stop_verify_infrastructure"
    assert (tmp_path / "runs" / "s001_verify_c1" / "run_record.json").is_file()


def test_no_controller_path_keeps_legacy_strictly_better_and_ledger_shape(tmp_path):
    calls = []
    entries = run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.05"))]), calls=calls)
    assert [entry["decision"] for entry in entries] == ["baseline", "discarded"]
    assert entries[1]["best_after"] == pytest.approx(0.60)
    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]
    assert "control" not in entries[1] and "verify" not in entries[1]
    assert "diff_application" not in entries[1] and "e1_candidate_path" not in entries[1]
    assert not (tmp_path / "runs" / "s001_e1").exists()


def test_malformed_e1_action_refuses_before_candidate_worker(tmp_path):
    calls = []

    class BadController(Controller):
        def decide_e1(self, context):
            self.e1_contexts.append(context)
            return d3c.D3CDecision("continue", 0, input_hash=context.input_hash())

    with pytest.raises(d3c.D3CContractError, match="E1 decision"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=BadController(), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert [call["run_id"] for call in calls] == ["s000_baseline"]
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    assert ledger[-1]["decision"] == "stop_controller_contract"


def test_malformed_e2_action_and_repeated_verify_refuse(tmp_path):
    class BadE2(Controller):
        def decide_e2(self, context):
            self.e2_contexts.append(context)
            return d3c.D3CDecision("skip", 0, input_hash=context.input_hash())

    with pytest.raises(d3c.D3CContractError, match="E2 decision"):
        run_campaign(tmp_path / "bad_e2", ScriptedChat([reply(lr("0.1", "0.2"))]),
                     controller=BadE2(), keep_rule=KeepRule(), verify_seeds=(41, 42))

    calls = []
    with pytest.raises(d3c.D3CContractError, match="after verify"):
        run_campaign(tmp_path / "twice", ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=Controller(e2_actions=("verify", "verify")), keep_rule=KeepRule(),
                     verify_seeds=(41, 42))
    assert len([call for call in calls if "_verify_" in call["run_id"]]) == 4


def test_malformed_keep_rule_and_missing_e1_state_refuse(tmp_path):
    with pytest.raises(d3c.D3CContractError, match="keep rule"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), controller=Controller(),
                     keep_rule=KeepRule("continue"), verify_seeds=(41, 42))

    budget = d3c.D3CBudget(1, 1, 0, 1, 1, 0, None, 1, None, None, 1, None)
    with pytest.raises(d3c.D3CContractError, match="missing its E1 state"):
        d3c.E2Context(epoch="E2", e1=None, e1_decision=d3c.D3CDecision("execute", 1), e1_decision_hash="",
                      provisional_outcome={"kind": "ok", "value": 0.6}, provisional_run={},
                      delta_vs_best=None, budget=budget)


@pytest.mark.parametrize("seeds", [None, (), (1,), (1, 2, 3), (1, 1), (42, 41), (True, 2), ("1", 2), "12",
                                  {41, 42}, {41: "a", 42: "b"}, (seed for seed in (41, 42))])
def test_malformed_or_missing_verify_seed_declarations_refuse_before_runs(tmp_path, seeds):
    with pytest.raises(d3c.D3CContractError, match="verify"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), controller=Controller(),
                     keep_rule=KeepRule(), verify_seeds=seeds)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True])
def test_verify_pair_rejects_non_finite_or_bool_values(value):
    with pytest.raises(d3c.D3CContractError, match="finite"):
        d3c.VerifyPair(seed=1, candidate={}, incumbent={}, candidate_value=value,
                       incumbent_value=0.6, delta=value)


def test_verify_pair_rejects_partial_or_inconsistent_delta():
    with pytest.raises(d3c.D3CContractError, match="delta"):
        d3c.VerifyPair(seed=1, candidate={}, incumbent={}, candidate_value=0.7, incumbent_value=0.6, delta=None)
    with pytest.raises(d3c.D3CContractError, match="delta"):
        d3c.VerifyPair(seed=1, candidate={}, incumbent={}, candidate_value=None, incumbent_value=0.6, delta=0.1)
    with pytest.raises(d3c.D3CContractError, match="candidate_value - incumbent_value"):
        d3c.VerifyPair(seed=1, candidate={}, incumbent={}, candidate_value=0.7, incumbent_value=0.6, delta=0.2)


def test_budget_refuses_usage_above_declared_caps():
    with pytest.raises(d3c.D3CContractError, match="exceeds worker_run_cap"):
        d3c.D3CBudget(1, 1, 0, 1, 1, 0, 1, 2, 0, None, 1, None)
    with pytest.raises(d3c.D3CContractError, match="exceeds llm_call_cap"):
        d3c.D3CBudget(1, 1, 0, 1, 1, 0, None, 1, None, 1, 2, 0)


def test_nested_forecast_is_deep_frozen_and_ledger_remains_stable(tmp_path):
    retained = {"nested": {"values": [1]}}

    class NestedController(Controller):
        def decide_e1(self, context):
            self.e1_contexts.append(context)
            decision = d3c.D3CDecision("execute", 1, forecast=retained,
                                       controller_version="nested-controller/v1", input_hash=context.input_hash())
            self.e1_decisions.append(decision)
            return decision

        def decide_e2(self, context):
            retained["nested"]["values"].append(2)  # retained caller-owned object must not alias the contract
            return super().decide_e2(context)

    controller, keep = NestedController(), KeepRule()
    entries = run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), controller=controller,
                           keep_rule=keep, verify_seeds=(41, 42))
    expected = {"nested": {"values": [1]}}
    assert d3c.thaw_json(keep.contexts[0].forecast) == expected
    assert entries[1]["control"]["e1"]["forecast"] == expected
    ledger_path = tmp_path / "runs" / "campaign_ledger.jsonl"
    ledger_before = ledger_path.read_bytes()
    entries_before = json.dumps(entries, sort_keys=True)
    retained["nested"]["values"].append(3)
    assert json.dumps(entries, sort_keys=True) == entries_before
    assert ledger_path.read_bytes() == ledger_before
    with pytest.raises(TypeError):
        controller.e1_decisions[0].forecast["nested"]["values"] = (9,)


@pytest.mark.parametrize("mutation", ["existing", "new"])
def test_e1_cannot_mutate_live_uncovered_incumbent_inputs(tmp_path, mutation):
    calls = []
    live = tmp_path / "runs" / "s000_baseline" / "code"

    class LiveMutator(Controller):
        def decide_e1(self, context):
            assert context.incumbent_path != live
            if mutation == "existing":
                (live / "config.yaml").write_text("lr: 999\n", encoding="utf-8")
            else:
                (live / "sitecustomize.py").write_text("raise RuntimeError('injected')\n", encoding="utf-8")
            return super().decide_e1(context)

    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=LiveMutator(), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert [call["run_id"] for call in calls] == ["s000_baseline"]


@pytest.mark.parametrize("target", ["incumbent_config", "incumbent_new", "candidate_code"])
def test_controller_snapshot_tamper_stops_before_any_candidate_worker(tmp_path, target):
    calls = []

    class SnapshotMutator(Controller):
        def decide_e1(self, context):
            if target == "incumbent_config":
                (context.incumbent_path / "config.yaml").write_text("lr: 999\n", encoding="utf-8")
            elif target == "incumbent_new":
                (context.incumbent_path / "sitecustomize.py").write_text("raise RuntimeError('injected')\n",
                                                                          encoding="utf-8")
            else:
                (context.candidate_path / "train.py").write_text("raise RuntimeError('tampered')\n", encoding="utf-8")
            return super().decide_e1(context)

    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=SnapshotMutator(), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert [call["run_id"] for call in calls] == ["s000_baseline"]


def test_candidate_snapshot_tamper_during_worker_stops_before_e2(tmp_path):
    calls, controller, keep = [], Controller(), KeepRule()
    candidate = tmp_path / "runs" / "s001_e1" / "candidate"

    class TamperingRunner(WorkingCopyRunner):
        def run(self, run_id, limits, **kwargs):
            calls.append(run_id)
            result = super().run(run_id, limits, **kwargs)
            if run_id == "s001":
                (candidate / "train.py").write_text("raise RuntimeError('late tamper')\n", encoding="utf-8")
            return result

    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
            LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test", runner_factory=TamperingRunner,
            controller=controller, keep_rule=keep, verify_seeds=(41, 42))
    assert calls == ["s000_baseline", "s001"]
    assert controller.e2_contexts == [] and keep.contexts == []


def test_e1_mutate_then_rebind_is_rejected_using_pre_callback_digest(tmp_path):
    calls = []

    class RebindE1(Controller):
        def decide_e1(self, context):
            mutated = d3c.thaw_json(context.diff_application)
            mutated["status"] = "duplicate"
            object.__setattr__(context, "diff_application", mutated)
            return d3c.D3CDecision("execute", 1, input_hash=context.input_hash())

    with pytest.raises(d3c.D3CContractError, match="context changed"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=RebindE1(), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert [call["run_id"] for call in calls] == ["s000_baseline"]


def test_e2_outcome_mutate_then_rebind_is_rejected_before_keep(tmp_path):
    calls, keep = [], KeepRule()

    class RebindE2(Controller):
        def decide_e2(self, context):
            mutated = d3c.thaw_json(context.provisional_outcome)
            mutated["value"] = 999.0
            object.__setattr__(context, "provisional_outcome", mutated)
            return d3c.D3CDecision("continue", 0, input_hash=context.input_hash())

    with pytest.raises(d3c.D3CContractError, match="context changed"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=RebindE2(), keep_rule=keep, verify_seeds=(41, 42))
    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]
    assert keep.contexts == []


def test_verify_record_mutate_then_rebind_is_rejected_before_keep(tmp_path):
    calls, keep = [], KeepRule()

    class RebindVerify(Controller):
        def decide_e2(self, context):
            if context.verify is not None:
                pair = context.verify.pairs[0]
                mutated = d3c.thaw_json(pair.candidate)
                mutated["outcome"]["value"] = 999.0
                object.__setattr__(pair, "candidate", mutated)
            return super().decide_e2(context)

    with pytest.raises(d3c.D3CContractError, match="context changed"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=RebindVerify(e2_actions=("verify", "continue")), keep_rule=keep,
                     verify_seeds=(41, 42))
    assert len([call for call in calls if "_verify_" in call["run_id"]]) == 4
    assert keep.contexts == []


def test_plain_wrong_input_hash_and_keep_rule_mutation_refuse(tmp_path):
    class WrongHash(Controller):
        def decide_e1(self, context):
            return d3c.D3CDecision("execute", 1, input_hash="0" * 64)

    with pytest.raises(d3c.D3CContractError, match="input_hash"):
        run_campaign(tmp_path / "wrong", ScriptedChat([reply(lr("0.1", "0.2"))]),
                     controller=WrongHash(), keep_rule=KeepRule(), verify_seeds=(41, 42))

    class MutatingKeep(KeepRule):
        def decide(self, context):
            mutated = d3c.thaw_json(context.provisional_outcome)
            mutated["value"] = 999.0
            object.__setattr__(context, "provisional_outcome", mutated)
            return d3c.D3CDecision("keep", 0, input_hash=context.input_hash())

    with pytest.raises(d3c.D3CContractError, match="context changed"):
        run_campaign(tmp_path / "keep", ScriptedChat([reply(lr("0.1", "0.2"))]), controller=Controller(),
                     keep_rule=MutatingKeep(), verify_seeds=(41, 42))


def _sample_verify_result():
    def record(run_id, role, pair_index, seed, value):
        return {"run_id": run_id, "executed": True, "charged_worker_run": True,
                "verify_role": role, "verify_pair": pair_index, "verify_seed": seed,
                "seeds": {"train": seed, "split": seed}, "outcome": {"kind": "ok", "value": value}}

    planned = tuple({"run_id": f"s001_verify_{role}{pair}", "pair_index": pair, "seed": seed, "role": name}
                    for pair, seed in enumerate((41, 42), start=1)
                    for role, name in (("c", "candidate"), ("i", "incumbent")))
    pairs = tuple(d3c.VerifyPair(seed=seed,
                                 candidate=record(f"s001_verify_c{pair}", "candidate", pair, seed, 0.7),
                                 incumbent=record(f"s001_verify_i{pair}", "incumbent", pair, seed, 0.6),
                                 candidate_value=0.7, incumbent_value=0.6, delta=0.7 - 0.6)
                  for pair, seed in enumerate((41, 42), start=1))
    return d3c.VerifyResult(r=2, seeds=(41, 42), pairs=pairs, planned_runs=planned)


def test_verify_result_rejects_unbound_plan_and_pair_records():
    valid = _sample_verify_result()
    planned = d3c.thaw_json(valid.planned_runs)
    planned[0]["run_id"] = "s001_verify_i1"
    with pytest.raises(d3c.D3CContractError, match="planned run"):
        dataclasses.replace(valid, planned_runs=tuple(planned))

    pair = valid.pairs[0]
    candidate = d3c.thaw_json(pair.candidate)
    candidate["charged_worker_run"] = False
    bad_pair = d3c.VerifyPair(seed=pair.seed, candidate=candidate, incumbent=pair.incumbent,
                              candidate_value=pair.candidate_value, incumbent_value=pair.incumbent_value,
                              delta=pair.delta)
    with pytest.raises(d3c.D3CContractError, match="pair record"):
        dataclasses.replace(valid, pairs=(bad_pair, valid.pairs[1]))

    candidate = d3c.thaw_json(pair.candidate)
    candidate["outcome"] = {"kind": "infrastructure_failure", "reason": "killed"}
    bad_pair = d3c.VerifyPair(seed=pair.seed, candidate=candidate, incumbent=pair.incumbent,
                              candidate_value=None, incumbent_value=None, delta=None)
    with pytest.raises(d3c.D3CContractError, match="infrastructure outcome"):
        dataclasses.replace(valid, pairs=(bad_pair, valid.pairs[1]))


def _promoted_path(context):
    return context.e1.candidate_path.parent.parent / f"s{context.e1.step:03d}" / "code"


def _mutate_uncovered(root, mutation):
    if mutation == "existing":
        (root / "config.yaml").write_text("lr: 999\n", encoding="utf-8")
    else:
        (root / "sitecustomize.py").write_text("raise RuntimeError('injected')\n", encoding="utf-8")


@pytest.mark.parametrize("actor", ["e2", "keep"])
@pytest.mark.parametrize("mutation", ["existing", "new"])
def test_promoted_runner_snapshot_tamper_stops_before_promotion(tmp_path, actor, mutation):
    calls, keep = [], KeepRule()

    class PromotedE2Mutator(Controller):
        def decide_e2(self, context):
            _mutate_uncovered(_promoted_path(context), mutation)
            return super().decide_e2(context)

    class PromotedKeepMutator(KeepRule):
        def decide(self, context):
            _mutate_uncovered(_promoted_path(context), mutation)
            return super().decide(context)

    controller = PromotedE2Mutator() if actor == "e2" else Controller()
    keep = PromotedKeepMutator() if actor == "keep" else keep
    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=controller, keep_rule=keep, verify_seeds=(41, 42))
    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    stopped = ledger[-1]
    assert stopped["decision"] == "stop_controller_contract"
    assert stopped["promoted_tree_sha256"] and stopped["e1_candidate_tree_sha256"]
    assert stopped["incumbent_after"].endswith("s000_baseline/code")
    assert stopped["control"]["e1"]["forecast"] == FORECAST


@pytest.mark.parametrize("mutation", ["existing", "new"])
def test_tamper_after_keep_before_next_e1_is_refused(tmp_path, mutation):
    class TamperingChat:
        def __init__(self):
            self.payloads = []

        def __call__(self, payload):
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                return reply(lr("0.1", "0.2")), {}
            _mutate_uncovered(tmp_path / "runs" / "s001" / "code", mutation)
            return reply(lr("0.2", "0.3")), {}

    controller = Controller()
    with pytest.raises(d3c.D3CContractError, match="live incumbent complete-tree digest changed before E1"):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(TamperingChat(), "fixture"),
            LIMITS, 2, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
            runner_factory=recording_factory([]), controller=controller, keep_rule=KeepRule(),
            verify_seeds=(41, 42))
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    assert [entry["decision"] for entry in ledger] == ["baseline", "kept", "stop_controller_contract"]
    assert ledger[1]["promoted_tree_sha256"] == ledger[2]["expected_incumbent_tree_sha256"]
    assert not (tmp_path / "runs" / "s002").exists()
    assert len(controller.e1_contexts) == 1


def test_baseline_promoted_tree_tamper_before_first_e1_is_refused(tmp_path):
    class TamperingChat:
        def __call__(self, payload):
            _mutate_uncovered(tmp_path / "runs" / "s000_baseline" / "code", "new")
            return reply(lr("0.1", "0.2")), {}

    controller = Controller()
    with pytest.raises(d3c.D3CContractError, match="live incumbent complete-tree digest changed before E1"):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(TamperingChat(), "fixture"),
            LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
            runner_factory=recording_factory([]), controller=controller, keep_rule=KeepRule(),
            verify_seeds=(41, 42))
    assert controller.e1_contexts == []
    assert not (tmp_path / "runs" / "s001").exists()


def test_accepted_e1_decision_is_anchored_against_retained_object_mutation(tmp_path):
    class MutatingRunner(WorkingCopyRunner):
        def run(self, run_id, limits, **kwargs):
            result = super().run(run_id, limits, **kwargs)
            if run_id == "s001":
                object.__setattr__(controller.e1_decisions[0], "forecast", {"mu": 999.0})
            return result

    controller, keep = Controller(), KeepRule()
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
        LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test", runner_factory=MutatingRunner,
        controller=controller, keep_rule=keep, verify_seeds=(41, 42))
    assert controller.e1_decisions[0].forecast == {"mu": 999.0}
    assert controller.e2_contexts[0].forecast == FORECAST
    assert keep.contexts[0].forecast == FORECAST
    assert entries[1]["control"]["e1"]["forecast"] == FORECAST
    assert entries[1]["control"]["e1"]["payload_hash"] == controller.e2_contexts[0].e1_decision_hash


def test_retained_e1_clone_mutation_between_callbacks_cannot_reach_e2_or_keep(tmp_path):
    class MutatingRunner(WorkingCopyRunner):
        def run(self, run_id, limits, **kwargs):
            result = super().run(run_id, limits, **kwargs)
            if run_id == "s001":
                object.__setattr__(controller.e1_contexts[0], "diff_application", {"status": "duplicate"})
                object.__setattr__(controller.e1_contexts[0], "step", 999)
            return result

    controller, keep = Controller(), KeepRule()
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
        LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test", runner_factory=MutatingRunner,
        controller=controller, keep_rule=keep, verify_seeds=(41, 42))
    assert controller.e1_contexts[0].step == 999
    assert controller.e2_contexts[0].e1.step == 1
    assert controller.e2_contexts[0].e1.diff_application["status"] == "applied"
    assert keep.contexts[0].e1.step == 1
    assert entries[1]["decision"] == "kept"


def test_retained_e2_clone_mutation_cannot_reach_keep_callback(tmp_path):
    controller = Controller()

    class MutatingKeep(KeepRule):
        def decide(self, context):
            object.__setattr__(controller.e2_contexts[0], "provisional_outcome", {"kind": "ok", "value": 999.0})
            assert context is not controller.e2_contexts[0]
            assert context.provisional_outcome["value"] == pytest.approx(0.70)
            return super().decide(context)

    entries = run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), controller=controller,
                           keep_rule=MutatingKeep(), verify_seeds=(41, 42))
    assert controller.e2_contexts[0].provisional_outcome["value"] == 999.0
    assert entries[1]["decision"] == "kept"


def test_pin_tree_refuses_escaping_symlink_and_hardlink(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "data.txt").write_text("outside\n", encoding="utf-8")
    (root / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(d3c.D3CContractError, match="escaping symlink"):
        d3c.pin_tree(root)
    (root / "escape").unlink()
    os.link(outside / "data.txt", root / "hardlink.txt")
    with pytest.raises(d3c.D3CContractError, match="hardlinked"):
        d3c.pin_tree(root)


def test_external_data_symlink_is_refused_before_baseline_worker(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    outside.mkdir()
    (outside / "train.csv").write_text("x,y\n1,0\n", encoding="utf-8")
    shutil.rmtree(node / "data")
    (node / "data").symlink_to(outside, target_is_directory=True)
    with pytest.raises(d3c.D3CContractError, match="escaping symlink"):
        run_v2_diff_campaign(
            spec(), node, tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
            LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
            runner_factory=recording_factory([]), controller=Controller(), keep_rule=KeepRule(),
            verify_seeds=(41, 42))
    assert not (tmp_path / "runs" / "s000_baseline").exists()
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    assert ledger[-1]["decision"] == "stop_controller_contract"


def _write_data_target(target: Path, files: dict[str, str] | None = None) -> str:
    target.mkdir(parents=True, exist_ok=True)
    files = files or {"train.csv": "x,y\n1,0\n"}
    entries = {}
    for relative, text in files.items():
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = text.encode("utf-8")
        path.write_bytes(raw)
        entries[relative] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = {"schema": "trackg_node_data/v1", "files": entries}
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (target / "data_manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _replace_node_data_with_link(node: Path, target: Path) -> None:
    shutil.rmtree(node / "data")
    (node / "data").symlink_to(target, target_is_directory=True)


def test_declared_external_data_link_is_accepted_when_manifest_matches(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    manifest_sha = _write_data_target(outside)
    _replace_node_data_with_link(node, outside)
    snapshot = d3c.pin_tree(node, data_manifest_sha256=manifest_sha)
    assert snapshot.manifest["data"]["kind"] == "symlink"
    assert snapshot.manifest["data"]["target"] == str(outside)
    assert snapshot.data_manifest_sha256 == manifest_sha
    snapshot.verify()
    calls = []
    entries = run_v2_diff_campaign(
        spec(), node, tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
        LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
        runner_factory=recording_factory(calls), controller=Controller(), keep_rule=KeepRule(),
        verify_seeds=(41, 42), data_manifest_sha256=manifest_sha)
    assert [entry["decision"] for entry in entries] == ["baseline", "kept"]
    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]


def test_declared_data_link_refuses_missing_or_non_symlink_data(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    manifest_sha = _write_data_target(outside)
    shutil.rmtree(node / "data")
    with pytest.raises(d3c.D3CContractError, match="must have exactly one top-level data symlink"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)
    (node / "data").mkdir()
    with pytest.raises(d3c.D3CContractError, match="must have exactly one top-level data symlink"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)


def test_declared_data_link_refuses_a_symlink_into_the_tree(tmp_path):
    node = make_node(tmp_path)
    manifest_sha = _write_data_target(node / "inside_data")
    _replace_node_data_with_link(node, node / "inside_data")
    with pytest.raises(d3c.D3CContractError, match="must resolve outside the pinned tree"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)


def test_declared_data_link_refuses_a_second_external_link(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    manifest_sha = _write_data_target(outside)
    _replace_node_data_with_link(node, outside)
    (node / "extra").symlink_to(outside, target_is_directory=True)
    with pytest.raises(d3c.D3CContractError, match="escaping symlink"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)


def test_declared_data_link_refuses_a_nested_external_link(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    manifest_sha = _write_data_target(outside)
    _replace_node_data_with_link(node, outside)
    (node / "model" / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(d3c.D3CContractError, match="escaping symlink"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)


def test_declared_data_link_refuses_a_nested_link_in_its_target(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    manifest_sha = _write_data_target(outside)
    _replace_node_data_with_link(node, outside)
    (outside / "nested").symlink_to(outside / "train.csv")
    with pytest.raises(d3c.D3CContractError, match="nested symlink"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)


def test_declared_data_link_refuses_manifest_pin_mismatch(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    _write_data_target(outside)
    _replace_node_data_with_link(node, outside)
    with pytest.raises(d3c.D3CContractError, match="data manifest sha256 differs"):
        d3c.pin_tree(node, data_manifest_sha256="a" * 64)


def test_declared_data_link_refuses_a_tampered_target_file(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    manifest_sha = _write_data_target(outside)
    _replace_node_data_with_link(node, outside)
    (outside / "train.csv").write_text("x,y\n9,9\n", encoding="utf-8")
    with pytest.raises(d3c.D3CContractError, match="differs from the pinned manifest"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)


def test_declared_data_link_refuses_missing_or_extra_target_files(tmp_path):
    node = make_node(tmp_path)
    outside = tmp_path / "outside_data"
    manifest_sha = _write_data_target(outside, {"train.csv": "x,y\n1,0\n", "val.csv": "x,y\n0,1\n"})
    _replace_node_data_with_link(node, outside)
    (outside / "val.csv").unlink()
    with pytest.raises(d3c.D3CContractError, match="data target files differ"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)
    manifest_sha = _write_data_target(outside, {"train.csv": "x,y\n1,0\n"})
    (outside / "unexpected.bin").write_bytes(b"extra")
    with pytest.raises(d3c.D3CContractError, match="data target files differ"):
        d3c.pin_tree(node, data_manifest_sha256=manifest_sha)


def test_e1_added_escaping_symlink_stops_before_candidate_worker(tmp_path):
    calls = []
    outside = tmp_path / "outside"
    outside.mkdir()

    class SymlinkController(Controller):
        def decide_e1(self, context):
            (context.incumbent_path / "escape").symlink_to(outside, target_is_directory=True)
            return super().decide_e1(context)

    with pytest.raises(d3c.D3CContractError, match="escaping symlink"):
        run_campaign(tmp_path, ScriptedChat([reply(lr("0.1", "0.2"))]), calls=calls,
                     controller=SymlinkController(), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert [call["run_id"] for call in calls] == ["s000_baseline"]


def test_source_snapshot_is_reverified_after_private_copy_and_run(tmp_path):
    calls = []
    source = tmp_path / "runs" / "s001_e1" / "incumbent"

    class SourceMutatingRunner(WorkingCopyRunner):
        def run(self, run_id, limits, **kwargs):
            calls.append(run_id)
            result = super().run(run_id, limits, **kwargs)
            if run_id == "s001":
                _mutate_uncovered(source, "new")
            return result

    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
            LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test", runner_factory=SourceMutatingRunner,
            controller=Controller(), keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert calls == ["s000_baseline", "s001"]
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    assert ledger[-1]["decision"] == "stop_controller_contract"
    assert ledger[-1]["control"]["e1"]["forecast"] == FORECAST
    assert [run["run_id"] for run in ledger[-1]["runs"]] == ["s001"]
    assert ledger[-1]["runs"][0]["executed"] is True
    assert ledger[-1]["budget"]["worker_runs_used"] == 2


def test_verify_post_run_verification_failure_retains_record_and_charge(tmp_path):
    source = tmp_path / "runs" / "s001_e1" / "incumbent"

    class SourceMutatingVerifyRunner(WorkingCopyRunner):
        def run(self, run_id, limits, **kwargs):
            result = super().run(run_id, limits, **kwargs)
            if run_id == "s001_verify_c1":
                _mutate_uncovered(source, "new")
            return result

    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
            LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
            runner_factory=SourceMutatingVerifyRunner, controller=Controller(e2_actions=("verify", "continue")),
            keep_rule=KeepRule(), verify_seeds=(41, 42))
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    stopped = ledger[-1]
    assert stopped["decision"] == "stop_controller_contract"
    assert stopped["control"]["e1"]["forecast"] == FORECAST
    assert stopped["control"]["e2"][-1]["action"] == "verify"
    assert stopped["budget"]["worker_runs_used"] == 3
    assert stopped["verify"]["charged_worker_runs"] == 1
    assert [run["run_id"] for run in stopped["verify"]["runs"]] == ["s001_verify_c1"]
    assert stopped["verify"]["runs"][0]["executed"] is True
    assert (tmp_path / "runs" / "s001_verify_c1" / "run_record.json").is_file()


@pytest.mark.parametrize("error_type", [OSError, RunnerError])
def test_verify_unexpected_worker_exception_writes_one_complete_stop(tmp_path, error_type):
    class ExplodingRunner(WorkingCopyRunner):
        def run(self, run_id, limits, **kwargs):
            if "_verify_" in run_id:
                raise error_type("synthetic verify failure")
            return super().run(run_id, limits, **kwargs)

    with pytest.raises(d3c.D3CContractError, match="pinned runner copy/run failed"):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
            LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test", runner_factory=ExplodingRunner,
            controller=Controller(e2_actions=("verify", "continue")), keep_rule=KeepRule(),
            verify_seeds=(41, 42))
    ledger = [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    assert [entry["decision"] for entry in ledger] == ["baseline", "stop_controller_contract"]
    stopped = ledger[-1]
    for key in ("manager_call", "proposal", "diff_recount", "diff_application", "promoted_tree_sha256",
                "control", "verify", "budget"):
        assert key in stopped, key
    assert stopped["control"]["e1"]["forecast"] == FORECAST
    assert stopped["control"]["e2"][-1]["action"] == "verify"
    assert stopped["budget"]["worker_runs_used"] == 2
    assert stopped["verify"]["charged_worker_runs"] == 0


def test_nested_snapshot_deletion_is_normalized_and_stops_completely(tmp_path):
    snapshot_root = tmp_path / "snapshot"
    snapshot_root.mkdir()
    (snapshot_root / "nested").mkdir()
    (snapshot_root / "nested" / "file.txt").write_text("x\n", encoding="utf-8")
    snapshot = d3c.pin_tree(snapshot_root)
    (snapshot_root / "nested" / "file.txt").unlink()
    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        snapshot.verify()

    class DeletingE2(Controller):
        def decide_e2(self, context):
            (context.e1.candidate_path / "config.yaml").unlink()
            return super().decide_e2(context)

    with pytest.raises(d3c.D3CContractError, match="tree snapshot tampered"):
        run_campaign(tmp_path / "campaign", ScriptedChat([reply(lr("0.1", "0.2"))]),
                     controller=DeletingE2(e2_actions=("verify", "continue")), keep_rule=KeepRule(),
                     verify_seeds=(41, 42))
    ledger = [json.loads(line) for line in (tmp_path / "campaign" / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]
    assert ledger[-1]["decision"] == "stop_controller_contract"
    assert ledger[-1]["control"]["e1"]["forecast"] == FORECAST
    assert ledger[-1]["budget"]["worker_runs_used"] == 2


def test_snapshot_oserror_is_normalized(monkeypatch):
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "file.txt").write_text("x\n", encoding="utf-8")
        snapshot = d3c.pin_tree(root)

        def broken_manifest(_path):
            raise FileNotFoundError("synthetic nested disappearance")

        monkeypatch.setattr(d3c, "_tree_manifest", broken_manifest)
        with pytest.raises(d3c.D3CContractError, match="verification failed"):
            snapshot.verify()


def test_verify_result_rejects_unordered_seed_containers():
    valid = _sample_verify_result()
    for seeds in ({41, 42}, {41: "a", 42: "b"}, (seed for seed in (41, 42))):
        with pytest.raises(d3c.D3CContractError, match="ordered list/tuple"):
            dataclasses.replace(valid, seeds=seeds)


def test_new_controller_module_stays_out_of_noise_floor_import_closure():
    code = ("import sys; sys.path.insert(0, 'src'); "
            "import autoresearch.trackg.noise_floor; "
            "assert 'autoresearch.trackg.controller_v2_diff' not in sys.modules")
    subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, check=True, capture_output=True, text=True)
