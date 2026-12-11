"""Paper B D.3c C1: injectable E1/E2, keep rule and r=2 verify (synthetic only)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoresearch.trackg import controller_v2_diff as d3c
from autoresearch.trackg.campaign_v2_diff import V2DiffCampaignError, run_v2_diff_campaign
from autoresearch.trackg.manager_v2_diff import V2DiffManager
from autoresearch.trackg.node_template import TrackGNodeSpec
from autoresearch.trackg.outcome import OK, RunOutcome
from autoresearch.trackg.runner import ResourceLimits, WorkingCopyRunner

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


def run_campaign(tmp_path, chat, *, calls=None, controller=None, keep_rule=None, verify_seeds=None):
    return run_v2_diff_campaign(spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(chat, "fixture"),
                                LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C1 test",
                                runner_factory=recording_factory(calls if calls is not None else []),
                                controller=controller, keep_rule=keep_rule, verify_seeds=verify_seeds)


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
    assert e2.e1 is e1 and e2.e1_decision is controller.e1_decisions[0]
    assert e2.forecast == FORECAST and e2.provisional_outcome["value"] == pytest.approx(0.55)
    assert e2.provisional_run["executed"] is True and e2.delta_vs_best == pytest.approx(-0.05)
    assert e2.budget.worker_runs_used == 2
    assert keep.contexts[0] is e2 and keep.contexts[0].forecast == FORECAST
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
    assert (tmp_path / "runs" / "s001_e1" / "code").is_dir()  # uncharged apply-check evidence only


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
    verify = ledger[-1]["verify"]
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
        d3c.E2Context(epoch="E2", e1=None, e1_decision=d3c.D3CDecision("execute", 1),
                      provisional_outcome={"kind": "ok", "value": 0.6}, provisional_run={},
                      delta_vs_best=None, budget=budget)


@pytest.mark.parametrize("seeds", [None, (), (1,), (1, 2, 3), (1, 1), (True, 2), ("1", 2), "12"])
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


def test_new_controller_module_stays_out_of_noise_floor_import_closure():
    code = ("import sys; sys.path.insert(0, 'src'); "
            "import autoresearch.trackg.noise_floor; "
            "assert 'autoresearch.trackg.controller_v2_diff' not in sys.modules")
    subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, check=True, capture_output=True, text=True)
