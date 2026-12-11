"""Paper B D.3c C2: worker-run/LLM-call caps and campaign summaries (synthetic only)."""
from __future__ import annotations

import json

import pytest

from autoresearch.trackg import controller_v2_diff as d3c
from autoresearch.trackg.campaign_v2_diff import (
    CAMPAIGN_SUMMARY_DECISION,
    CAMPAIGN_SUMMARY_SCHEMA,
    D3C_LLM_CALL_CAP,
    D3C_WORKER_RUN_CAP,
    V2DiffCampaignError,
    run_v2_diff_campaign,
)
from autoresearch.trackg.manager_v2_diff import V2DiffManager
from autoresearch.trackg.outcome import RunOutcome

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


def run_capped(tmp_path, replies, *, worker_run_cap, llm_call_cap, budget=None, controller=None,
               keep_rule=None, verify_seeds=None, calls=None, max_infra_reruns=2):
    budget = llm_call_cap if budget is None else budget
    chat = ScriptedChat(replies)
    calls = [] if calls is None else calls
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(chat, "fixture"), LIMITS, budget,
        enable_v2_diff=True, unisolated_reason="synthetic C2 test",
        runner_factory=recording_factory(calls), controller=controller, keep_rule=keep_rule,
        verify_seeds=verify_seeds, worker_run_cap=worker_run_cap, llm_call_cap=llm_call_cap,
        max_infra_reruns=max_infra_reruns)
    return entries, chat, calls


def script_outcomes(monkeypatch, plan):
    """Script outcomes at log parsing, leaving real worker execution and records intact."""
    from autoresearch.trackg import runner as runner_mod
    real = runner_mod.parse_run_log
    queues = {key: list(value) for key, value in plan.items()}

    def fake(log_path, process, node_spec, **kwargs):
        run_id = log_path.parent.name
        for prefix, queue in queues.items():
            if run_id.startswith(prefix) and queue:
                return queue.pop(0)
        return real(log_path, process, node_spec, **kwargs)

    monkeypatch.setattr(runner_mod, "parse_run_log", fake)


def ledger(tmp_path):
    return [json.loads(line) for line in (tmp_path / "runs" / "campaign_ledger.jsonl").read_text().splitlines()]


def summary(tmp_path):
    return json.loads((tmp_path / "runs" / "campaign_summary.json").read_text())


def executed_count(entries):
    normal = sum(bool(run.get("executed")) for entry in entries for run in entry.get("runs", []))
    verify = sum(bool(run.get("executed")) for entry in entries
                 for run in (entry.get("verify") or {}).get("runs", []))
    return normal + verify


def test_d3c_cap_constants_are_twenty_worker_runs_and_eighty_calls():
    assert D3C_WORKER_RUN_CAP == 20
    assert D3C_LLM_CALL_CAP == 80


def test_worker_cap_counts_baseline_retry_provisional_and_all_four_verify_runs(tmp_path, monkeypatch):
    script_outcomes(monkeypatch, {"s000_baseline": [RunOutcome.infrastructure_failure("killed", signal=9)]})
    controller = Controller(e2_actions=("verify", "continue"), llm_calls=2)
    entries, chat, calls = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=7, llm_call_cap=10, budget=10,
        controller=controller, keep_rule=KeepRule("discard"), verify_seeds=(41, 42))

    assert [call["run_id"] for call in calls] == [
        "s000_baseline", "s000_baseline_r1", "s001",
        "s001_verify_c1", "s001_verify_i1", "s001_verify_c2", "s001_verify_i2"]
    assert [entry["decision"] for entry in entries] == ["baseline", "discarded", CAMPAIGN_SUMMARY_DECISION]
    assert entries[1]["verify"]["charged_worker_runs"] == 4 and entries[1]["verify"]["complete"] is True
    assert executed_count(entries) == 7
    assert len(chat.payloads) == 1

    e1_budget = controller.e1_contexts[0].budget
    assert (e1_budget.worker_run_cap, e1_budget.worker_runs_used, e1_budget.worker_runs_remaining) == (7, 2, 5)
    assert (e1_budget.llm_call_cap, e1_budget.llm_calls_used, e1_budget.llm_calls_remaining) == (10, 1, 9)
    assert controller.e2_contexts[0].budget.llm_calls_used == 3
    assert controller.e2_contexts[-1].budget.worker_runs_used == 7
    assert controller.e2_contexts[-1].budget.worker_runs_remaining == 0

    result = summary(tmp_path)
    assert result["worker_runs"] == 7 and result["ended_on"] == "worker_runs"
    assert result["llm_calls"] == 3 and result["proposals"] == 1
    assert result["best"] == pytest.approx(0.60)


def test_worker_cap_suppresses_an_infrastructure_retry_at_zero_remaining(tmp_path, monkeypatch):
    script_outcomes(monkeypatch, {"s001": [RunOutcome.infrastructure_failure("killed", signal=9)]})
    entries, _, calls = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=2, llm_call_cap=2, budget=2,
        max_infra_reruns=2)

    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]
    assert entries[1]["decision"] == "worker_runs"
    assert entries[1]["runs"][0]["outcome"]["kind"] == "infrastructure_failure"
    result = summary(tmp_path)
    assert result["worker_runs"] == 2 and result["ended_on"] == "worker_runs"
    assert result["proposals"] == 1 and result["llm_calls"] == 1


def test_llm_cap_counts_skips_invalid_proposals_and_controller_calls(tmp_path):
    controller = Controller(e1_action="skip", llm_calls=1)
    entries, chat, calls = run_capped(
        tmp_path, [reply(lr("0.1", "0.2")), "not json", reply(lr("0.1", "0.3"))],
        worker_run_cap=20, llm_call_cap=5, budget=8, controller=controller,
        keep_rule=KeepRule(), verify_seeds=(41, 42))

    assert [entry["decision"] for entry in entries] == [
        "baseline", "skipped", "invalid_proposal", "skipped", CAMPAIGN_SUMMARY_DECISION]
    assert [call["run_id"] for call in calls] == ["s000_baseline"]
    assert len(chat.payloads) == 3
    first, second = (context.budget for context in controller.e1_contexts)
    assert (first.llm_call_cap, first.llm_calls_used, first.llm_calls_remaining) == (5, 1, 4)
    assert (second.llm_calls_used, second.llm_calls_remaining) == (4, 1)
    assert (first.worker_run_cap, first.worker_runs_used, first.worker_runs_remaining) == (20, 1, 19)

    result = summary(tmp_path)
    assert result["ended_on"] == "llm_call_cap"
    assert result["worker_runs"] == 1 and result["llm_calls"] == 5 and result["proposals"] == 3
    assert result["proposal_cap"] == 8


def test_zero_report_controller_calls_complete_the_in_flight_step_at_the_llm_cap(tmp_path):
    controller = Controller(e2_actions=("continue",), llm_calls=1)
    entries, _, _ = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=5, llm_call_cap=2, budget=2,
        controller=controller, keep_rule=KeepRule("keep"), verify_seeds=(41, 42))

    assert [entry["decision"] for entry in entries] == ["baseline", "kept", CAMPAIGN_SUMMARY_DECISION]
    assert controller.e2_contexts[0].budget.llm_calls_used == 2
    assert controller.e2_contexts[0].budget.llm_calls_remaining == 0
    result = summary(tmp_path)
    assert result["ended_on"] == "llm_call_cap"
    assert result["worker_runs"] == 2 and result["llm_calls"] == 2
    assert result["best"] == pytest.approx(0.70)


def test_controller_reported_calls_that_exceed_the_llm_cap_are_refused(tmp_path):
    calls = []
    with pytest.raises(V2DiffCampaignError, match="cap exceeded"):
        run_capped(tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=5, llm_call_cap=2, budget=2,
                   controller=Controller(e1_action="skip", llm_calls=2), keep_rule=KeepRule(),
                   verify_seeds=(41, 42), calls=calls)

    assert [call["run_id"] for call in calls] == ["s000_baseline"]
    assert not (tmp_path / "runs" / "campaign_summary.json").exists()
    assert ledger(tmp_path)[-1]["decision"] == "stop_over_cap"
    assert ledger(tmp_path)[-1]["llm_calls"] == 3


@pytest.mark.parametrize("remaining", [1, 2, 3])
def test_verify_with_one_to_three_worker_runs_left_ends_no_fundable_candidate(tmp_path, remaining):
    controller = Controller(e2_actions=("verify", "continue"))
    entries, _, calls = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=remaining + 2, llm_call_cap=20,
        budget=20, controller=controller, keep_rule=KeepRule("discard"), verify_seeds=(41, 42))

    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]
    assert [entry["decision"] for entry in entries] == [
        "baseline", "no_fundable_candidate", CAMPAIGN_SUMMARY_DECISION]
    assert "verify" not in entries[1]
    assert controller.e2_contexts[0].budget.worker_runs_remaining == remaining
    result = summary(tmp_path)
    assert result["ended_on"] == "no_fundable_candidate"
    assert result["worker_runs"] == remaining + 2 - remaining
    assert result["llm_calls"] == 1 and result["proposals"] == 1


def test_verify_with_zero_worker_runs_left_ends_worker_runs(tmp_path):
    controller = Controller(e2_actions=("verify", "continue"))
    entries, _, calls = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=2, llm_call_cap=20, budget=20,
        controller=controller, keep_rule=KeepRule(), verify_seeds=(41, 42))

    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]
    assert entries[1]["decision"] == "worker_runs" and "verify" not in entries[1]
    assert summary(tmp_path)["ended_on"] == "worker_runs"


def test_llm_cap_takes_precedence_over_an_unfundable_verify(tmp_path):
    controller = Controller(e2_actions=("verify", "continue"), llm_calls=0)
    entries, _, calls = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=4, llm_call_cap=1, budget=1,
        controller=controller, keep_rule=KeepRule(), verify_seeds=(41, 42))

    assert [call["run_id"] for call in calls] == ["s000_baseline", "s001"]
    assert entries[1]["decision"] == "llm_call_cap" and "verify" not in entries[1]
    assert summary(tmp_path)["ended_on"] == "llm_call_cap"


def test_worker_cap_takes_precedence_when_llm_cap_is_also_reached(tmp_path):
    controller = Controller(e2_actions=("continue",), llm_calls=0)
    entries, _, _ = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=2, llm_call_cap=1, budget=1,
        controller=controller, keep_rule=KeepRule("discard"), verify_seeds=(41, 42))

    assert [entry["decision"] for entry in entries] == ["baseline", "discarded", CAMPAIGN_SUMMARY_DECISION]
    result = summary(tmp_path)
    assert result["worker_runs"] == 2 and result["llm_calls"] == 1
    assert result["ended_on"] == "worker_runs"


def test_summary_reports_the_final_kept_incumbent_and_best(tmp_path):
    entries, _, _ = run_capped(
        tmp_path, [reply(lr("0.1", "0.2"))], worker_run_cap=2, llm_call_cap=5, budget=5)

    assert [entry["decision"] for entry in entries] == ["baseline", "kept", CAMPAIGN_SUMMARY_DECISION]
    result = summary(tmp_path)
    assert result["ended_on"] == "worker_runs"
    assert result["incumbent"] == entries[1]["incumbent_after"]
    assert result["incumbent"].endswith("s001/code")
    assert result["best"] == entries[1]["best_after"] == pytest.approx(0.70)


def test_summary_file_and_distinct_summary_ledger_line_agree(tmp_path):
    entries, chat, calls = run_capped(tmp_path, [], worker_run_cap=1, llm_call_cap=80, budget=80)

    assert [call["run_id"] for call in calls] == ["s000_baseline"]
    assert chat.payloads == []
    result = summary(tmp_path)
    assert result["schema"] == CAMPAIGN_SUMMARY_SCHEMA
    assert result["worker_runs"] == 1 and result["llm_calls"] == 0
    assert result["proposals"] == 0 and result["ended_on"] == "worker_runs"
    assert result["incumbent"] == entries[0]["incumbent_after"]
    assert result["best"] == entries[0]["best_after"] == pytest.approx(0.60)
    assert ledger(tmp_path) == entries
    assert [entry["decision"] for entry in entries] == ["baseline", CAMPAIGN_SUMMARY_DECISION]
    assert entries[-1]["summary"] == result
    assert sum(entry["decision"] == CAMPAIGN_SUMMARY_DECISION for entry in entries) == 1
    assert executed_count(entries) == result["worker_runs"]


@pytest.mark.parametrize(
    "caps,budget",
    [
        ({"worker_run_cap": 5}, 5),
        ({"llm_call_cap": 5}, 5),
        ({"worker_run_cap": True, "llm_call_cap": 5}, 5),
        ({"worker_run_cap": 5, "llm_call_cap": True}, 5),
        ({"worker_run_cap": 0, "llm_call_cap": 5}, 5),
        ({"worker_run_cap": 5, "llm_call_cap": 0}, 5),
        ({"worker_run_cap": -1, "llm_call_cap": 5}, 5),
        ({"worker_run_cap": 5, "llm_call_cap": -1}, 5),
        ({"worker_run_cap": 5.0, "llm_call_cap": 5}, 5),
        ({"worker_run_cap": 5, "llm_call_cap": 5.0}, 5),
        ({"worker_run_cap": 5, "llm_call_cap": 5}, 4),
    ],
)
def test_malformed_partial_or_nonbinding_budget_caps_refuse_before_runs(tmp_path, caps, budget):
    chat = ScriptedChat([])
    with pytest.raises(V2DiffCampaignError):
        run_v2_diff_campaign(
            spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(chat, "fixture"), LIMITS, budget,
            enable_v2_diff=True, unisolated_reason="synthetic C2 test", **caps)
    assert not (tmp_path / "runs").exists()
    assert chat.payloads == []


def test_budget_refuses_partial_cap_pairs_and_accepts_consistent_cap_facts():
    with pytest.raises(d3c.D3CContractError, match="configured together"):
        d3c.D3CBudget(5, 1, 4, 5, 1, 4, 5, 1, 4, None, 1, None)
    with pytest.raises(d3c.D3CContractError, match="configured together"):
        d3c.D3CBudget(5, 1, 4, 5, 1, 4, None, 1, None, 5, 1, 4)
    budget = d3c.D3CBudget(20, 1, 19, 20, 1, 19, 20, 1, 19, 80, 1, 79)
    assert budget.to_dict()["worker_runs_remaining"] == 19
    assert budget.to_dict()["llm_calls_remaining"] == 79


def test_not_run_duplicate_costs_no_worker_run_but_does_cost_its_manager_call(tmp_path):
    entries, _, calls = run_capped(
        tmp_path, [reply(lr("0.1", "0.2")), reply(lr("0.2", "0.1"))],
        worker_run_cap=3, llm_call_cap=2, budget=2)

    assert [entry["decision"] for entry in entries] == [
        "baseline", "kept", "not_run_duplicate", CAMPAIGN_SUMMARY_DECISION]
    assert len(calls) == 3  # the runner is invoked for the duplicate, but it does not execute
    assert entries[2]["runs"][0]["executed"] is False
    assert executed_count(entries) == 2
    result = summary(tmp_path)
    assert result["worker_runs"] == 2 and result["llm_calls"] == 2
    assert result["proposals"] == 2 and result["ended_on"] == "llm_call_cap"


def test_many_transient_controller_entries_are_all_retained(tmp_path):
    controller = Controller(e1_action="skip")
    entries, _, _ = run_capped(
        tmp_path, [reply(lr("0.1", "0.2")) for _ in range(10)],
        worker_run_cap=20, llm_call_cap=10, budget=10, controller=controller,
        keep_rule=KeepRule(), verify_seeds=(41, 42))
    assert [entry["decision"] for entry in entries] == [
        "baseline", *(["skipped"] * 10), CAMPAIGN_SUMMARY_DECISION]
    assert [entry["step"] for entry in entries[1:-1]] == list(range(1, 11))
    assert ledger(tmp_path) == entries


def test_uncapped_no_controller_path_has_no_summary_and_keeps_ledger_shape(tmp_path):
    calls = []
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
        LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C2 test",
        runner_factory=recording_factory(calls))

    assert [entry["decision"] for entry in entries] == ["baseline", "kept"]
    assert ledger(tmp_path) == entries
    assert not (tmp_path / "runs" / "campaign_summary.json").exists()
    assert all(entry["decision"] != CAMPAIGN_SUMMARY_DECISION for entry in entries)
    assert "control" not in entries[1] and "verify" not in entries[1]


def test_uncapped_controller_path_reports_none_caps_and_has_no_summary(tmp_path):
    controller = Controller(e1_action="skip")
    entries = run_v2_diff_campaign(
        spec(), make_node(tmp_path), tmp_path / "runs", V2DiffManager(ScriptedChat([reply(lr("0.1", "0.2"))]), "fixture"),
        LIMITS, 1, enable_v2_diff=True, unisolated_reason="synthetic C2 test",
        controller=controller, keep_rule=KeepRule(), verify_seeds=(41, 42))

    assert [entry["decision"] for entry in entries] == ["baseline", "skipped"]
    budget = controller.e1_contexts[0].budget
    assert budget.worker_run_cap is None and budget.worker_runs_remaining is None
    assert budget.llm_call_cap is None and budget.llm_calls_remaining is None
    assert budget.worker_runs_used == 1 and budget.llm_calls_used == 1
    assert ledger(tmp_path) == entries
    assert not (tmp_path / "runs" / "campaign_summary.json").exists()
