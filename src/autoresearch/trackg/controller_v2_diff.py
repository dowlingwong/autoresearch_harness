"""Injectable D.3c C1 controller contract for the v2-diff engine.

The v2-diff campaign is the code-diff engine named by Paper B's D.3c scoping
memo.  This module is deliberately harness-side and has no Paper B imports.  A
paper adapter can translate its own prior/controller objects to these small
dataclasses without moving control-plane state transitions out of the harness.

Epochs
======

* ``E1Context`` is built after the manager's diff has been parsed and
  apply-checked in an uncharged working-copy snapshot, immediately before the
  normal worker path.  ``D3CController.decide_e1`` returns ``execute`` or
  ``skip``.  A skip has already paid for the manager call and runs no worker.
* ``E2Context`` is built from the executed proposal's provisional outcome.  It
  carries the exact E1 context and decision (therefore the E1 forecast).
  ``D3CController.decide_e2`` returns ``continue`` or ``verify``.  ``verify`` is
  feasible only for an ``ok`` provisional outcome and causes exactly four
  charged worker runs: candidate/incumbent pairs at the two declared seeds.  If
  verification completes, E2 is called once more with the verify response.
* ``D3CKeepRule.decide`` then makes the final ``keep``/``discard`` decision from
  that same E2 context.  The legacy strictly-better rule is not consulted when
  this injectable path is in use.

Controllers are trusted in-process callbacks, not an OS sandbox against a
deliberately spawned mutator or worker self-tampering.  Each callback receives a
fresh clone of recursively frozen JSON and separate incumbent/candidate
snapshots, never the live run incumbent or a private canonical context.  The campaign pins complete tree
manifests (including uncovered files, new files and modes) and verifies the
live tree and both snapshots before and after every callback.  Escaping
symlinks and hardlinked regular files are refused, so a snapshot cannot retain
a writable external alias.  A mutation is a contract STOP before another
worker can consume it.

The campaign owns all transitions, accounting and ledger writes.  Controllers
only return decisions.  ``worker_runs`` on a decision is the required charge
(execute = 1, verify = 4, all final/no-run actions = 0).  C2 enforces the paired
worker-run and LLM-call caps in the campaign; the baseline is a charged worker
run, so the first E1 context reports ``worker_runs_used == 1`` after a successful
baseline.  Every actual execution (including infrastructure retries and verify
runs) is charged; E1 skips and not-run diffs are not.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Protocol, Sequence

from autoresearch.trackg.diff_support import EvaluatedStates, apply_diff, code_state_hashes
from autoresearch.trackg.node_template import TrackGNodeSpec
from autoresearch.trackg.proposal_v2_diff import DiffProposal

D3C_CONTROL_SCHEMA = "trackg_d3c_control/v1"
D3C_VERIFY_SCHEMA = "trackg_d3c_verify/v1"
VERIFY_R = 2
VERIFY_WORKER_RUNS = 2 * VERIFY_R

_E1_ACTIONS = frozenset({"execute", "skip"})
_E2_ACTIONS = frozenset({"continue", "verify"})
_KEEP_ACTIONS = frozenset({"keep", "discard"})
_REQUIRED_WORKER_RUNS = {"execute": 1, "skip": 0, "continue": 0,
                         "verify": VERIFY_WORKER_RUNS, "keep": 0, "discard": 0}


class D3CContractError(ValueError):
    """A malformed controller contract or missing epoch state; fail closed."""


def _freeze_json(value: Any, name: str) -> Any:
    """Recursively copy JSON into immutable mappings/tuples; reject non-JSON values."""
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise D3CContractError(f"{name} must not contain NaN or infinity")
        return value
    if isinstance(value, Mapping):
        payload: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise D3CContractError(f"{name} mapping keys must be strings")
            payload[key] = _freeze_json(item, f"{name}.{key}")
        return MappingProxyType(payload)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{name}[{index}]") for index, item in enumerate(value))
    raise D3CContractError(f"{name} contains non-JSON value {type(value).__name__}")


def _thaw_json(value: Any) -> Any:
    """Return a fresh mutable JSON copy of a recursively frozen value."""
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


def thaw_json(value: Any) -> Any:
    """Public deep-copy helper for ledger records built from frozen contexts."""
    return _thaw_json(value)


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(_thaw_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise D3CContractError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class D3CBudget:
    """Budget facts visible at E1/E2.

    ``proposal_cap`` is the existing v2-diff proposal/trial cap.  In capped mode
    it is non-binding and must be at least ``llm_call_cap``.  Worker/LLM caps are
    supplied together by C2 or are both ``None`` on the legacy uncapped path;
    used/remaining facts are reported at every E1/E2 call.
    """

    proposal_cap: int
    proposal_calls_used: int
    proposal_calls_remaining: int
    trial_cap: int
    trials_used: int
    trials_remaining: int
    worker_run_cap: int | None
    worker_runs_used: int
    worker_runs_remaining: int | None
    llm_call_cap: int | None
    llm_calls_used: int
    llm_calls_remaining: int | None

    def __post_init__(self) -> None:
        for name in ("proposal_cap", "proposal_calls_used", "proposal_calls_remaining",
                     "trial_cap", "trials_used", "trials_remaining", "worker_runs_used", "llm_calls_used"):
            _nonnegative_int(getattr(self, name), name)
        for name in ("worker_run_cap", "llm_call_cap", "worker_runs_remaining", "llm_calls_remaining"):
            value = getattr(self, name)
            if value is not None:
                _nonnegative_int(value, name)
        if self.proposal_cap < 1 or self.trial_cap < 1:
            raise D3CContractError("proposal/trial caps must be positive")
        if self.proposal_calls_used > self.proposal_cap or self.trials_used > self.trial_cap:
            raise D3CContractError("proposal/trial usage exceeds its cap")
        if self.proposal_calls_remaining != self.proposal_cap - self.proposal_calls_used:
            raise D3CContractError("proposal_calls_remaining is inconsistent")
        if self.trials_remaining != self.trial_cap - self.trials_used:
            raise D3CContractError("trials_remaining is inconsistent")
        if self.worker_run_cap is None:
            if self.worker_runs_remaining is not None:
                raise D3CContractError("worker_runs_remaining requires worker_run_cap")
        else:
            if self.worker_runs_used > self.worker_run_cap:
                raise D3CContractError("worker_runs_used exceeds worker_run_cap")
            if self.worker_runs_remaining != self.worker_run_cap - self.worker_runs_used:
                raise D3CContractError("worker_runs_remaining is inconsistent")
        if self.llm_call_cap is None:
            if self.llm_calls_remaining is not None:
                raise D3CContractError("llm_calls_remaining requires llm_call_cap")
        else:
            if self.llm_calls_used > self.llm_call_cap:
                raise D3CContractError("llm_calls_used exceeds llm_call_cap")
            if self.llm_calls_remaining != self.llm_call_cap - self.llm_calls_used:
                raise D3CContractError("llm_calls_remaining is inconsistent")
        if (self.worker_run_cap is None) != (self.llm_call_cap is None):
            raise D3CContractError("worker_run_cap and llm_call_cap must be configured together")

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class D3CDecision:
    """One controller/keep-rule response, including its required run charge."""

    action: str
    worker_runs: int
    llm_calls: int = 0
    forecast: Mapping[str, Any] = field(default_factory=dict)
    detail: Mapping[str, Any] = field(default_factory=dict)
    controller_version: str = "unknown"
    input_hash: str = ""

    def __post_init__(self) -> None:
        if self.action not in _REQUIRED_WORKER_RUNS:
            raise D3CContractError(f"unknown D.3c action {self.action!r}")
        expected = _REQUIRED_WORKER_RUNS[self.action]
        if type(self.worker_runs) is not int or self.worker_runs != expected:
            raise D3CContractError(f"action {self.action!r} requires worker_runs={expected}, got {self.worker_runs!r}")
        _nonnegative_int(self.llm_calls, "llm_calls")
        if not isinstance(self.controller_version, str) or not self.controller_version:
            raise D3CContractError("controller_version must be a non-empty string")
        if not isinstance(self.input_hash, str):
            raise D3CContractError("input_hash must be a string")
        object.__setattr__(self, "forecast", _freeze_json(self.forecast, "forecast"))
        object.__setattr__(self, "detail", _freeze_json(self.detail, "detail"))

    def _payload(self) -> dict[str, Any]:
        return {"action": self.action, "worker_runs": self.worker_runs, "llm_calls": self.llm_calls,
                "forecast": _thaw_json(self.forecast), "detail": _thaw_json(self.detail),
                "controller_version": self.controller_version, "input_hash": self.input_hash}

    def payload_hash(self) -> str:
        """Digest of the complete decision, including the nested E1 forecast."""
        return _canonical_hash(self._payload())

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "payload_hash": self.payload_hash()}


@dataclass(frozen=True)
class E1Context:
    """Leak-safe post-apply-check, pre-execution state for one proposal."""

    epoch: Literal["E1"]
    step: int
    proposal: DiffProposal
    incumbent_path: Path
    candidate_path: Path
    incumbent_tree_sha256: str
    candidate_tree_sha256: str
    history: tuple[Mapping[str, Any], ...]
    best: float | None
    diff_application: Mapping[str, Any]
    budget: D3CBudget
    node: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.epoch != "E1" or type(self.step) is not int or self.step < 1:
            raise D3CContractError("E1Context needs epoch E1 and a positive step")
        if not isinstance(self.proposal, DiffProposal):
            raise D3CContractError("E1Context needs the parsed DiffProposal")
        if not isinstance(self.incumbent_path, Path) or not isinstance(self.candidate_path, Path):
            raise D3CContractError("E1Context paths must be pathlib.Path values")
        if not self.incumbent_path.is_dir() or not self.candidate_path.is_dir():
            raise D3CContractError("E1Context incumbent/candidate path is missing")
        for name in ("incumbent_tree_sha256", "candidate_tree_sha256"):
            digest = getattr(self, name)
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise D3CContractError(f"E1Context {name} must be a sha256")
        application = _freeze_json(self.diff_application, "diff_application")
        if application.get("status") not in {"applied", "refused", "inert", "duplicate"} \
                or not isinstance(application.get("provenance"), Mapping):
            raise D3CContractError("E1Context has no complete diff application/provenance state")
        object.__setattr__(self, "diff_application", application)
        if not isinstance(self.budget, D3CBudget):
            raise D3CContractError("E1Context needs D3CBudget state")
        object.__setattr__(self, "node", _freeze_json(self.node, "node"))
        history = tuple(_freeze_json(item, "history item") for item in self.history)
        object.__setattr__(self, "history", history)

    def to_record(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "step": self.step,
                "proposal": {"schema_version": self.proposal.schema_version,
                             "rationale": self.proposal.rationale, "summary": self.proposal.summary,
                             "objective": self.proposal.objective, "diff": self.proposal.diff},
                "incumbent_path": str(self.incumbent_path), "candidate_path": str(self.candidate_path),
                "incumbent_tree_sha256": self.incumbent_tree_sha256,
                "candidate_tree_sha256": self.candidate_tree_sha256,
                "history": _thaw_json(self.history), "best": self.best,
                "diff_application": _thaw_json(self.diff_application), "budget": self.budget.to_dict(),
                "node": _thaw_json(self.node)}

    def input_hash(self) -> str:
        return _canonical_hash(self.to_record())


@dataclass(frozen=True)
class VerifyPair:
    seed: int
    candidate: Mapping[str, Any]
    incumbent: Mapping[str, Any]
    candidate_value: float | None
    incumbent_value: float | None
    delta: float | None

    def __post_init__(self) -> None:
        _nonnegative_int(self.seed, "verify seed")
        object.__setattr__(self, "candidate", _freeze_json(self.candidate, "verify candidate record"))
        object.__setattr__(self, "incumbent", _freeze_json(self.incumbent, "verify incumbent record"))
        for name in ("candidate_value", "incumbent_value", "delta"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)
                                      or not math.isfinite(value)):
                raise D3CContractError(f"{name} must be a finite number or None")
        if (self.candidate_value is None) != (self.incumbent_value is None) or (self.delta is None) != (
                self.candidate_value is None or self.incumbent_value is None):
            raise D3CContractError("verify delta requires both finite candidate and incumbent values")
        if self.candidate_value is not None and self.incumbent_value is not None \
                and self.delta != self.candidate_value - self.incumbent_value:
            raise D3CContractError("verify delta must equal candidate_value - incumbent_value")

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "candidate": _thaw_json(self.candidate), "incumbent": _thaw_json(self.incumbent),
                "candidate_value": self.candidate_value, "incumbent_value": self.incumbent_value,
                "delta": self.delta}


@dataclass(frozen=True)
class VerifyResult:
    """Completed r=2 verification: two candidate/incumbent pairs, four runs."""

    r: int
    seeds: tuple[int, ...]
    pairs: tuple[VerifyPair, ...]
    planned_runs: tuple[Mapping[str, Any], ...]
    charged_worker_runs: int = VERIFY_WORKER_RUNS

    def __post_init__(self) -> None:
        if not isinstance(self.seeds, (list, tuple)):
            raise D3CContractError("VerifyResult seeds must be an ordered list/tuple")
        if type(self.r) is not int or self.r != VERIFY_R or len(self.seeds) != VERIFY_R or len(self.pairs) != VERIFY_R:
            raise D3CContractError(f"verify requires exactly r={VERIFY_R} seed pairs")
        seeds = tuple(_nonnegative_int(seed, "verify seed") for seed in self.seeds)
        if len(set(seeds)) != VERIFY_R or not seeds[0] < seeds[1]:
            raise D3CContractError("verify seeds must be distinct and strictly increasing")
        if type(self.charged_worker_runs) is not int or self.charged_worker_runs != VERIFY_WORKER_RUNS \
                or len(self.planned_runs) != VERIFY_WORKER_RUNS:
            raise D3CContractError(f"verify must charge exactly {VERIFY_WORKER_RUNS} planned worker runs")
        if tuple(pair.seed for pair in self.pairs) != seeds:
            raise D3CContractError("verify pairs do not match the declared seeds")
        planned = tuple(_freeze_json(run, "verify planned run") for run in self.planned_runs)
        prefixes: set[str] = set()
        for index, run in enumerate(planned):
            pair_index, role_index = divmod(index, 2)
            pair_number, seed = pair_index + 1, seeds[pair_index]
            role = "candidate" if role_index == 0 else "incumbent"
            run_id = run.get("run_id")
            match = re.fullmatch(r"(.+)_verify_([ci])([12])", run_id) if isinstance(run_id, str) else None
            if match is None:
                raise D3CContractError("verify planned run has a non-canonical run_id")
            prefixes.add(match.group(1))
            if match.group(2) != ("c" if role == "candidate" else "i") or match.group(3) != str(pair_number) \
                    or run.get("pair_index") != pair_number or run.get("seed") != seed or run.get("role") != role:
                raise D3CContractError("verify planned runs do not bind the declared candidate/incumbent pairs")
        if len(prefixes) != 1:
            raise D3CContractError("verify planned runs must share one step prefix")
        for pair_index, pair in enumerate(self.pairs, start=1):
            seed = seeds[pair_index - 1]
            for role, record, planned_index in (("candidate", pair.candidate, 2 * (pair_index - 1)),
                                                 ("incumbent", pair.incumbent, 2 * (pair_index - 1) + 1)):
                expected = planned[planned_index]
                if record.get("run_id") != expected.get("run_id") or record.get("executed") is not True \
                        or record.get("charged_worker_run") is not True \
                        or record.get("verify_role") != role or record.get("verify_pair") != pair_index \
                        or record.get("verify_seed") != seed:
                    raise D3CContractError("verify pair record is not bound to its planned charged run")
                record_seeds = record.get("seeds")
                if not isinstance(record_seeds, Mapping) or record_seeds.get("train") != seed \
                        or record_seeds.get("split") != seed:
                    raise D3CContractError("verify pair record does not use the declared seed")
                outcome = record.get("outcome")
                if not isinstance(outcome, Mapping) or outcome.get("kind") not in {"ok", "divergent"}:
                    raise D3CContractError("completed verify cannot contain an infrastructure outcome")
                value = pair.candidate_value if role == "candidate" else pair.incumbent_value
                if outcome.get("kind") == "ok":
                    if not isinstance(value, (int, float)) or isinstance(value, bool) \
                            or not math.isfinite(value) or outcome.get("value") != value:
                        raise D3CContractError("verify pair value does not match its ok run record")
                elif value is not None:
                    raise D3CContractError("a divergent verify run must have no comparison value")
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "planned_runs", planned)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": D3C_VERIFY_SCHEMA, "r": self.r, "seeds": list(self.seeds),
                "planned_runs": _thaw_json(self.planned_runs),
                "pairs": [pair.to_dict() for pair in self.pairs],
                "charged_worker_runs": self.charged_worker_runs, "complete": True}


@dataclass(frozen=True)
class E2Context:
    """Provisional outcome plus the exact E1 state/decision and optional verify."""

    epoch: Literal["E2"]
    e1: E1Context
    e1_decision: D3CDecision
    e1_decision_hash: str
    provisional_outcome: Mapping[str, Any]
    provisional_run: Mapping[str, Any]
    delta_vs_best: float | None
    budget: D3CBudget
    verify: VerifyResult | None = None

    def __post_init__(self) -> None:
        if self.epoch != "E2" or not isinstance(self.e1, E1Context):
            raise D3CContractError("E2Context is missing its E1 state")
        if not isinstance(self.e1_decision, D3CDecision) or self.e1_decision.action != "execute":
            raise D3CContractError("E2Context is missing its executed E1 decision")
        if self.e1_decision.input_hash != self.e1.input_hash():
            raise D3CContractError("E1 decision is not bound to the E1 context")
        if self.e1_decision_hash != self.e1_decision.payload_hash():
            raise D3CContractError("E1 decision payload digest changed before E2")
        if not isinstance(self.budget, D3CBudget):
            raise D3CContractError("E2Context needs D3CBudget state")
        outcome = _freeze_json(self.provisional_outcome, "provisional_outcome")
        if outcome.get("kind") not in {"ok", "divergent", "infrastructure_failure"}:
            raise D3CContractError("E2Context has no valid provisional outcome")
        object.__setattr__(self, "provisional_outcome", outcome)
        object.__setattr__(self, "provisional_run", _freeze_json(self.provisional_run, "provisional_run"))
        if self.verify is not None and not isinstance(self.verify, VerifyResult):
            raise D3CContractError("E2Context verify state must be a VerifyResult")
        if self.verify is not None and outcome.get("kind") != "ok":
            raise D3CContractError("only an ok provisional outcome may carry verify state")

    @property
    def forecast(self) -> Mapping[str, Any]:
        return self.e1_decision.forecast

    @property
    def e1_context(self) -> E1Context:
        return self.e1

    def to_record(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "e1": self.e1.to_record(), "e1_decision": self.e1_decision.to_dict(),
                "e1_decision_hash": self.e1_decision_hash,
                "provisional_outcome": _thaw_json(self.provisional_outcome),
                "provisional_run": _thaw_json(self.provisional_run), "delta_vs_best": self.delta_vs_best,
                "budget": self.budget.to_dict(), "verify": self.verify.to_dict() if self.verify else None}

    def input_hash(self) -> str:
        return _canonical_hash(self.to_record())


def clone_budget(budget: D3CBudget) -> D3CBudget:
    if not isinstance(budget, D3CBudget):
        raise D3CContractError("clone_budget needs a D3CBudget")
    return D3CBudget(**budget.to_dict())


def clone_decision(decision: D3CDecision) -> D3CDecision:
    """Reconstruct a fresh private decision, including fresh nested JSON."""
    if not isinstance(decision, D3CDecision):
        raise D3CContractError("clone_decision needs a D3CDecision")
    return D3CDecision(action=decision.action, worker_runs=decision.worker_runs,
                       llm_calls=decision.llm_calls, forecast=_thaw_json(decision.forecast),
                       detail=_thaw_json(decision.detail), controller_version=decision.controller_version,
                       input_hash=decision.input_hash)


def clone_verify_pair(pair: VerifyPair) -> VerifyPair:
    return VerifyPair(seed=pair.seed, candidate=_thaw_json(pair.candidate),
                      incumbent=_thaw_json(pair.incumbent), candidate_value=pair.candidate_value,
                      incumbent_value=pair.incumbent_value, delta=pair.delta)


def clone_verify_result(result: VerifyResult) -> VerifyResult:
    """Reconstruct a fresh verify response from private canonical frozen state."""
    if not isinstance(result, VerifyResult):
        raise D3CContractError("clone_verify_result needs a VerifyResult")
    return VerifyResult(r=result.r, seeds=tuple(result.seeds),
                        pairs=tuple(clone_verify_pair(pair) for pair in result.pairs),
                        planned_runs=_thaw_json(result.planned_runs),
                        charged_worker_runs=result.charged_worker_runs)


def clone_e1_context(context: E1Context) -> E1Context:
    """Return a fresh callback-owned E1 object with no shared nested JSON."""
    if not isinstance(context, E1Context):
        raise D3CContractError("clone_e1_context needs an E1Context")
    proposal = DiffProposal(rationale=context.proposal.rationale, summary=context.proposal.summary,
                            objective=context.proposal.objective, diff=context.proposal.diff,
                            schema_version=context.proposal.schema_version)
    return E1Context(epoch="E1", step=context.step, proposal=proposal,
                     incumbent_path=Path(str(context.incumbent_path)),
                     candidate_path=Path(str(context.candidate_path)),
                     incumbent_tree_sha256=context.incumbent_tree_sha256,
                     candidate_tree_sha256=context.candidate_tree_sha256,
                     history=_thaw_json(context.history), best=context.best,
                     diff_application=_thaw_json(context.diff_application), budget=clone_budget(context.budget),
                     node=_thaw_json(context.node))


def clone_e2_context(context: E2Context) -> E2Context:
    """Return a fresh callback-owned E2 object, including fresh E1/verify state."""
    if not isinstance(context, E2Context):
        raise D3CContractError("clone_e2_context needs an E2Context")
    return E2Context(epoch="E2", e1=clone_e1_context(context.e1),
                     e1_decision=clone_decision(context.e1_decision), e1_decision_hash=context.e1_decision_hash,
                     provisional_outcome=_thaw_json(context.provisional_outcome),
                     provisional_run=_thaw_json(context.provisional_run), delta_vs_best=context.delta_vs_best,
                     budget=clone_budget(context.budget),
                     verify=clone_verify_result(context.verify) if context.verify else None)


def clone_context(context: E1Context | E2Context) -> E1Context | E2Context:
    """Dispatch a fresh callback clone without exposing the private canonical object."""
    if isinstance(context, E1Context):
        return clone_e1_context(context)
    if isinstance(context, E2Context):
        return clone_e2_context(context)
    raise D3CContractError("clone_context needs an E1Context or E2Context")


class D3CController(Protocol):
    def decide_e1(self, context: E1Context) -> D3CDecision: ...

    def decide_e2(self, context: E2Context) -> D3CDecision: ...


class D3CKeepRule(Protocol):
    def decide(self, context: E2Context) -> D3CDecision: ...


def validate_verify_seeds(seeds: Sequence[int] | None) -> tuple[int, ...]:
    """Refuse absent, malformed, unordered, duplicated or non-r=2 declarations."""
    if not isinstance(seeds, (list, tuple)):
        raise D3CContractError(f"controller mode requires an ordered list/tuple of {VERIFY_R} verify seeds")
    if len(seeds) != VERIFY_R:
        raise D3CContractError(f"verify requires exactly {VERIFY_R} declared seeds, got {len(seeds)}")
    values = tuple(_nonnegative_int(seed, "verify seed") for seed in seeds)
    if len(set(values)) != VERIFY_R or not values[0] < values[1]:
        raise D3CContractError("verify seeds must be distinct and strictly increasing")
    return values


def validate_e1_decision(decision: Any) -> D3CDecision:
    if not isinstance(decision, D3CDecision) or decision.action not in _E1_ACTIONS:
        raise D3CContractError("E1 decision must be D3CDecision(execute|skip)")
    return decision


def validate_e2_decision(decision: Any, *, after_verify: bool = False) -> D3CDecision:
    if not isinstance(decision, D3CDecision):
        raise D3CContractError("E2 decision must be a D3CDecision")
    if after_verify:
        if decision.action != "continue":
            raise D3CContractError("after verify, E2 must resolve with continue (keep_rule decides keep/discard)")
    elif decision.action not in _E2_ACTIONS:
        raise D3CContractError("E2 decision must be D3CDecision(continue|verify)")
    return decision


def validate_keep_decision(decision: Any) -> D3CDecision:
    if not isinstance(decision, D3CDecision) or decision.action not in _KEEP_ACTIONS:
        raise D3CContractError("keep rule must return D3CDecision(keep|discard)")
    return decision


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _validate_declared_data_link(root_resolved: Path, link_path: Path, resolved: Path,
                                 expected_manifest_sha256: str) -> None:
    """Validate the one declared top-level ``data`` symlink against its pinned manifest.

    The link stays a link (never materialized).  Its resolved target must be outside
    the pinned tree, contain a regular ``data_manifest.json`` whose sha256 equals the
    expected pin, and match every manifest file's path, size and sha256 with no
    nested symlink, special file, missing file or unexpected file.
    """
    if resolved == root_resolved or root_resolved in resolved.parents:
        raise D3CContractError(
            f"the top-level data symlink must resolve outside the pinned tree: {link_path} -> {resolved}")
    if not resolved.is_dir():
        raise D3CContractError(f"the top-level data symlink target is not a directory: {link_path} -> {resolved}")
    manifest_path = resolved / "data_manifest.json"
    try:
        manifest_info = manifest_path.lstat()
    except OSError as error:
        raise D3CContractError(f"the data target has no data_manifest.json: {manifest_path}") from error
    if stat.S_ISLNK(manifest_info.st_mode) or not stat.S_ISREG(manifest_info.st_mode):
        raise D3CContractError(f"the data target data_manifest.json is not a regular file: {manifest_path}")
    try:
        manifest_raw = manifest_path.read_bytes()
    except OSError as error:
        raise D3CContractError(f"cannot read the data manifest: {manifest_path}: {error}") from error
    if hashlib.sha256(manifest_raw).hexdigest() != expected_manifest_sha256:
        raise D3CContractError(
            f"the data manifest sha256 differs from the pinned manifest: {manifest_path}")
    try:
        payload = json.loads(manifest_raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise D3CContractError(f"the data manifest is not valid JSON: {manifest_path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), dict):
        raise D3CContractError(f"the data manifest must be an object with a files mapping: {manifest_path}")
    files = payload["files"]
    declared: dict[str, dict[str, Any]] = {}
    for relative, meta in files.items():
        if not isinstance(relative, str) or not relative or relative in {".", ".."} \
                or "\\" in relative or Path(relative).is_absolute() \
                or any(part in {"", ".", ".."} for part in Path(relative).parts):
            raise D3CContractError(f"the data manifest has a malformed file path: {relative!r}")
        if relative == "data_manifest.json":
            raise D3CContractError("the data manifest must not list itself as a data file")
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str) \
                or not _SHA256_RE.fullmatch(meta["sha256"]) \
                or type(meta.get("bytes")) is not int or meta["bytes"] < 0:
            raise D3CContractError(f"the data manifest has malformed metadata for {relative!r}")
        declared[relative] = meta

    actual: dict[str, Path] = {}

    def walk(path: Path, relative: str) -> None:
        try:
            names = sorted(os.listdir(path))
        except OSError as error:
            raise D3CContractError(f"cannot list the data target directory {path}: {error}") from error
        for name in names:
            child = path / name
            child_relative = f"{relative}/{name}" if relative else name
            info = child.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise D3CContractError(f"nested symlink is not allowed in a validated data target: {child}")
            if stat.S_ISDIR(info.st_mode):
                walk(child, child_relative)
            elif stat.S_ISREG(info.st_mode):
                actual[child_relative] = child
            else:
                raise D3CContractError(f"unsupported special file in data target: {child}")

    walk(resolved, "")
    expected_paths = set(declared) | {"data_manifest.json"}
    if set(actual) != expected_paths:
        missing = sorted(expected_paths - set(actual))
        unexpected = sorted(set(actual) - expected_paths)
        raise D3CContractError(
            f"data target files differ from the pinned manifest: missing={missing[:5]} unexpected={unexpected[:5]}")
    for relative, meta in declared.items():
        path = actual[relative]
        digest = hashlib.sha256()
        size = 0
        try:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    size += len(chunk)
                    digest.update(chunk)
        except OSError as error:
            raise D3CContractError(f"cannot read data target file {path}: {error}") from error
        if size != meta["bytes"] or digest.hexdigest() != meta["sha256"]:
            raise D3CContractError(f"data target file differs from the pinned manifest: {relative}")


def _tree_manifest(root: Path, *, data_manifest_sha256: str | None = None) -> dict[str, Any]:
    """Hash every directory entry, including uncovered/new files and symlinks.

    With an expected data-manifest sha256, exactly one top-level ``data`` symlink to
    an external target carrying that manifest and its matching files is allowed.
    """
    if data_manifest_sha256 is not None and (not isinstance(data_manifest_sha256, str)
                                             or not _SHA256_RE.fullmatch(data_manifest_sha256)):
        raise D3CContractError("expected data manifest sha256 must be a lowercase sha256")
    root = Path(root)
    if not root.is_dir():
        raise D3CContractError(f"tree snapshot root is missing: {root}")
    root_resolved = root.resolve()
    manifest: dict[str, Any] = {}

    def visit(path: Path, relative: str) -> None:
        info = path.lstat()
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_ISLNK(info.st_mode):
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise D3CContractError(f"unresolvable symlink in tree snapshot: {path}") from error
            escaping = resolved != root_resolved and root_resolved not in resolved.parents
            if relative == "data":
                if data_manifest_sha256 is not None:
                    _validate_declared_data_link(root_resolved, path, resolved, data_manifest_sha256)
                elif escaping:
                    raise D3CContractError(f"escaping symlink is not allowed in a pinned tree: {path} -> {resolved}")
            elif escaping:
                raise D3CContractError(f"escaping symlink is not allowed in a pinned tree: {path} -> {resolved}")
            manifest[relative] = {"kind": "symlink", "target": os.readlink(path), "mode": mode}
        elif stat.S_ISDIR(info.st_mode):
            manifest[relative] = {"kind": "dir", "mode": mode}
            for name in sorted(os.listdir(path)):
                visit(path / name, f"{relative}/{name}" if relative else name)
        elif stat.S_ISREG(info.st_mode):
            if info.st_nlink > 1:
                raise D3CContractError(f"hardlinked files are not allowed in a pinned tree: {path}")
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            manifest[relative] = {"kind": "file", "mode": mode, "size": info.st_size,
                                  "sha256": digest.hexdigest()}
        else:
            raise D3CContractError(f"unsupported special file in tree snapshot: {path}")

    visit(root, "")
    if data_manifest_sha256 is not None:
        if "data" not in manifest or manifest["data"].get("kind") != "symlink":
            raise D3CContractError(
                "a pinned tree with a data manifest pin must have exactly one top-level data symlink")
    return manifest


def _tree_digest(manifest: Mapping[str, Any]) -> str:
    return _canonical_hash(manifest)


@dataclass(frozen=True)
class TreeSnapshot:
    """A complete-tree binding retained privately by the campaign."""

    path: Path
    manifest: Mapping[str, Any]
    sha256: str
    data_manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or not self.path.is_dir():
            raise D3CContractError("tree snapshot path is missing")
        if self.data_manifest_sha256 is not None and (
                not isinstance(self.data_manifest_sha256, str)
                or not _SHA256_RE.fullmatch(self.data_manifest_sha256)):
            raise D3CContractError("tree snapshot data manifest sha256 must be a lowercase sha256")
        object.__setattr__(self, "manifest", _freeze_json(self.manifest, "tree manifest"))
        if self.sha256 != _tree_digest(self.manifest):
            raise D3CContractError("tree snapshot digest does not match its manifest")

    def verify(self) -> None:
        try:
            current = _tree_manifest(self.path, data_manifest_sha256=self.data_manifest_sha256)
        except D3CContractError:
            raise
        except Exception as error:
            raise D3CContractError(f"tree snapshot verification failed: {self.path}: {error}") from error
        if _tree_digest(current) != self.sha256:
            raise D3CContractError(f"tree snapshot tampered: {self.path}")


def pin_tree(path: str | Path, *, data_manifest_sha256: str | None = None) -> TreeSnapshot:
    """Harness-side helper: pin a complete tree and return its verified binding."""
    root = Path(path)
    try:
        manifest = _tree_manifest(root, data_manifest_sha256=data_manifest_sha256)
    except D3CContractError:
        raise
    except Exception as error:
        raise D3CContractError(f"could not pin tree {root}: {type(error).__name__}: {error}") from error
    return TreeSnapshot(root, manifest, _tree_digest(manifest), data_manifest_sha256)


@dataclass(frozen=True)
class PreparedE1:
    """Private snapshot bindings; only ``context`` is given to a controller."""

    context: E1Context
    live_incumbent: TreeSnapshot
    incumbent_snapshot: TreeSnapshot
    candidate_snapshot: TreeSnapshot

    def verify(self) -> None:
        self.live_incumbent.verify()
        self.incumbent_snapshot.verify()
        self.candidate_snapshot.verify()


def prepare_e1(
    *,
    spec: TrackGNodeSpec,
    incumbent_dir: Path,
    runs_root: Path,
    step_tag: str,
    proposal: DiffProposal,
    diff_text: str,
    history: Sequence[Mapping[str, Any]],
    best: float | None,
    budget: D3CBudget,
    evaluated: EvaluatedStates,
    frozen_pin: Mapping[str, str],
    expected_incumbent_state: str | None,
    expected_incumbent_tree_sha256: str,
    interpreter: str,
    data_manifest_sha256: str | None = None,
) -> PreparedE1:
    """Create pinned incumbent/candidate snapshots and apply-check without a worker run.

    The controller sees only the snapshots.  Provisional and verify runners
    consume the pinned incumbent snapshot after :meth:`PreparedE1.verify`; the
    live incumbent is never exposed to a callback.
    """
    from autoresearch.trackg import isolation  # local: keep the protocol module's import surface small

    preflight_dir = runs_root / f"{step_tag}_e1"
    incumbent_snapshot_path = preflight_dir / "incumbent"
    work = preflight_dir / "work"
    candidate_snapshot_path = preflight_dir / "candidate"
    try:
        if not isinstance(expected_incumbent_tree_sha256, str) \
                or not re.fullmatch(r"[0-9a-f]{64}", expected_incumbent_tree_sha256):
            raise D3CContractError("E1 preflight is missing the expected complete-tree incumbent digest")
        live = pin_tree(incumbent_dir, data_manifest_sha256=data_manifest_sha256)
        if live.sha256 != expected_incumbent_tree_sha256:
            raise D3CContractError("live incumbent complete-tree digest changed before E1")
        preflight_dir.mkdir()
        shutil.copytree(incumbent_dir, incumbent_snapshot_path, symlinks=True)
        live.verify()
        if isolation.frozen_file_hashes(incumbent_snapshot_path, spec.frozen_paths) != dict(frozen_pin):
            raise D3CContractError("E1 preflight frozen-file pin differs from the campaign pin")
        _, raw_state = code_state_hashes(incumbent_snapshot_path, spec.to_base_node_spec())
        if expected_incumbent_state is not None and raw_state != expected_incumbent_state:
            raise D3CContractError("E1 preflight incumbent code state differs from the campaign state")
        shutil.copytree(incumbent_snapshot_path, work, symlinks=True)
        application = apply_diff(work, diff_text, spec.to_base_node_spec(), evaluated=evaluated,
                                 allow_new_files=spec.allow_new_files, interpreter=interpreter)
        shutil.copytree(work, candidate_snapshot_path, symlinks=True)
        incumbent = pin_tree(incumbent_snapshot_path, data_manifest_sha256=data_manifest_sha256)
        candidate = pin_tree(candidate_snapshot_path, data_manifest_sha256=data_manifest_sha256)
        if live.sha256 != incumbent.sha256:
            raise D3CContractError("E1 incumbent snapshot is not a complete copy of the live incumbent")
    except D3CContractError:
        raise
    except Exception as error:
        raise D3CContractError(f"E1 preflight failed: {type(error).__name__}: {error}") from error

    node = {"name": spec.name, "metric_name": spec.metric_name, "metric_direction": spec.metric_direction,
            "run_budget": {"kind": spec.run_budget.kind, "value": spec.run_budget.value},
            "seed_env": {"train": spec.seed_env[0], "split": spec.seed_env[1]},
            "node_spec_sha256": spec.raw_sha256}
    context = E1Context(epoch="E1", step=budget.proposal_calls_used, proposal=proposal,
                        incumbent_path=incumbent_snapshot_path, candidate_path=candidate_snapshot_path,
                        incumbent_tree_sha256=incumbent.sha256, candidate_tree_sha256=candidate.sha256,
                        history=tuple(history), best=best,
                        diff_application={"status": application.status, "applied": application.applied,
                                          "provenance": dict(application.provenance)},
                        budget=budget, node=node)
    return PreparedE1(context=context, live_incumbent=live, incumbent_snapshot=incumbent,
                      candidate_snapshot=candidate)
