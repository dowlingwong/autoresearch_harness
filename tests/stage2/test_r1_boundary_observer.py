"""§4F I1 (20 Dec 2026): the opt-in boundary observer of ``run_real_campaign``.

The observer is shown the complete loop state only after a decision is durably committed
(record appended and fsynced, guard released, events fsynced, incumbent updated, budget
consumed) and before any work of the next decision.  ``CampaignPause`` from the observer is the
only way to pause; a failed verification refuses and never calls the observer.  unittest style
follows the repository convention.  AI-assisted; ENGINEERING_ONLY.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from autoresearch.control_plane import campaign as C
from autoresearch.control_plane.campaign import (
    BoundaryIntegrityError,
    BoundaryState,
    CampaignPause,
    run_real_campaign,
)
from autoresearch.manager.base import ManagerProposal
from autoresearch.memory.append_store import TrialAppendStore
from autoresearch.memory.event_store import CampaignEventStore
from autoresearch.nodes.registry import load_registered_node
from autoresearch.worker.base import WorkerResult

ROOT = Path(__file__).resolve().parents[2]
TRIALS = [
    {"learning_rate": "0.002", "metric": 0.90},
    {"learning_rate": "0.003", "metric": 0.97},
    {"learning_rate": "0.004", "metric": 0.96},
    {"learning_rate": "0.005", "metric": 0.99},
    {"learning_rate": "0.006", "metric": 0.98},
]
TIMING = {"timestamp", "timestamp_start", "timestamp_end", "wall_clock_seconds", "event_id",
          "elapsed_seconds", "started"}


class _Worker:
    mode = "config_writing_worker"

    def __init__(self, node_root: Path, trials: list[dict], raise_at: int | None = None) -> None:
        self.node_root = Path(node_root)
        self._trials = list(trials)
        self.raise_at = raise_at

    def run_trial(self, proposal, node_spec, budget_index):
        if self.raise_at is not None and int(budget_index) == self.raise_at:
            raise CampaignPause("raised by the worker, not the observer")
        spec = self._trials[int(budget_index) - 1]
        (self.node_root / "train.py").write_text(f"LEARNING_RATE = {spec['learning_rate']}\n", encoding="utf-8")
        return WorkerResult(worker_mode=self.mode, changed_files=("train.py",), success=True,
                            parsed_metrics={node_spec.metric_name: spec["metric"]}, raw_log_ref="fake.log",
                            patch_ref="fake.diff", git_commit_before="b", git_commit_after="a")


class _Backend:
    mode = "static_backend"
    deterministic = True

    def __init__(self, node_spec) -> None:
        self._p = ManagerProposal(manager_mode=self.mode, proposal_summary="static", proposal_rationale="r",
                                  target_files=node_spec.editable_paths,
                                  objective=f"Change {node_spec.editable_symbols[0]} from 1 to 2.", extra={})

    def propose_next_trial(self, status, memory_context, node_spec):
        return self._p


class _Recorder:
    def __init__(self, pause_at: set[int] = frozenset(), raise_other: bool = False) -> None:
        self.pause_at = set(pause_at)
        self.raise_other = raise_other
        self.seen: list[BoundaryState] = []

    def __call__(self, state: BoundaryState) -> None:
        self.seen.append(state)
        if self.raise_other:
            raise RuntimeError("observer failure is not a pause")
        if state.budget_index in self.pause_at:
            raise CampaignPause(f"fixture trigger at {state.budget_index}")


class _ExtraEventStore(CampaignEventStore):
    """Appends one more event after the guard release of decision *at* (outstanding work)."""

    def __init__(self, path, at: int) -> None:
        super().__init__(path)
        self.at = at

    def append(self, event):
        out = super().append(event)
        if event.event_type == "pending_guard_released" and str(event.trial_id).endswith(f"{self.at:03d}"):
            from autoresearch.control_plane.events import CampaignEvent
            super().append(CampaignEvent.create(campaign_id=event.campaign_id, trial_id=event.trial_id,
                                                event_type="late_effect", payload={}))
        return out


class _LedgerDroppingStore(CampaignEventStore):
    """Removes the last durable ledger line at the guard release of decision *at* (lost commit)."""

    def __init__(self, path, ledger: Path, at: int) -> None:
        super().__init__(path)
        self.ledger, self.at = ledger, at

    def append(self, event):
        out = super().append(event)
        if event.event_type == "pending_guard_released" and str(event.trial_id).endswith(f"{self.at:03d}"):
            lines = self.ledger.read_text().splitlines(keepends=True)
            self.ledger.write_text("".join(lines[:-1]))
        return out


def _norm(value):
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items() if k not in TIMING}
    if isinstance(value, list):
        return [_norm(v) for v in value]
    return value


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


class TestBoundaryObserver(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_registered_node("lr_synthetic", repo_root=ROOT)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _dir(self, name: str) -> Path:
        d = self.tmp / name
        shutil.copytree(ROOT / "nodes" / "lr_synthetic", d / "node")
        (d / "node" / "train.py").write_text("LEARNING_RATE = 0.001\n", encoding="utf-8")
        return d

    def _run(self, d: Path, *, observer=None, event_store=None, raise_at=None, **extra):
        event_store = event_store or CampaignEventStore(d / "events.jsonl")
        return run_real_campaign(
            node_spec=self.spec, campaign_id="bo", budget=len(TRIALS), manager_mode="baseline_manager",
            memory_mode="none", records_path=d / "trials.jsonl",
            worker=_Worker(d / "node", TRIALS, raise_at=raise_at), proposal_backend=_Backend(self.spec),
            event_store=event_store, initial_current_best=0.95, boundary_observer=observer, **extra)

    def _uninterrupted(self):
        d = self._dir("full")
        result = self._run(d)
        return d, result

    def test_default_is_unchanged_and_no_pause_observer_changes_nothing(self) -> None:
        d0, r0 = self._uninterrupted()
        d1 = self._dir("observed")
        rec = _Recorder()
        r1 = self._run(d1, observer=rec)
        self.assertEqual(r0.to_dict(), {"campaign_id": "bo", "records_path": str(d0 / "trials.jsonl"),
                                        "records_written": 5, "dry_run": False})
        self.assertNotIn("paused", r1.to_dict())
        self.assertEqual(_norm(_jsonl(d0 / "trials.jsonl")), _norm(_jsonl(d1 / "trials.jsonl")))
        self.assertEqual([e["event_type"] for e in _jsonl(d0 / "events.jsonl")],
                         [e["event_type"] for e in _jsonl(d1 / "events.jsonl")])
        self.assertEqual([s.budget_index for s in rec.seen], [1, 2, 3, 4, 5])

    def test_boundary_state_is_after_the_full_commit(self) -> None:
        d = self._dir("states")
        rec = _Recorder()
        self._run(d, observer=rec)
        for i, s in enumerate(rec.seen):
            self.assertEqual(s.schema, C.BOUNDARY_SCHEMA)
            self.assertEqual(s.budget_index, i + 1)
            self.assertEqual(s.next_budget_index, i + 2)
            self.assertEqual(s.consumed_trials, i + 1)
            self.assertEqual(s.records_on_disk, i + 1)
            self.assertEqual(s.last_event_type, "pending_guard_released")
            self.assertEqual(s.terminal, i == len(TRIALS) - 1)
            self.assertEqual(s.state_sha256, C._canonical_sha256(s.digest_fields()))
            self.assertEqual(len(s.incumbent_stack), len(s.incumbent_stack_digest))
        self.assertEqual([s.current_best for s in rec.seen], [0.95, 0.97, 0.97, 0.99, 0.99])
        self.assertEqual(len({s.state_sha256 for s in rec.seen}), len(rec.seen))

    def test_pause_then_resume_equals_uninterrupted(self) -> None:
        d0, _ = self._uninterrupted()
        d = self._dir("split")
        rec = _Recorder(pause_at={2})
        r = self._run(d, observer=rec)
        self.assertTrue(r.paused)
        self.assertEqual(r.pause["next_budget_index"], 3)
        self.assertEqual(r.pause["state_sha256"], rec.seen[-1].state_sha256)
        events = _jsonl(d / "events.jsonl")
        self.assertEqual(events[-1]["event_type"], "campaign_paused")
        self.assertNotIn("campaign_completed", [e["event_type"] for e in events])
        self.assertEqual(len(TrialAppendStore(d / "trials.jsonl").read_all()), 2)
        s = rec.seen[-1]
        rec2 = _Recorder()
        # the resumed segment, in the shape a caller passes the boundary state back
        r2 = run_real_campaign(
            node_spec=self.spec, campaign_id="bo", budget=len(TRIALS), manager_mode="baseline_manager",
            memory_mode="none", records_path=d / "trials.jsonl", worker=_Worker(d / "node", TRIALS),
            proposal_backend=_Backend(self.spec), event_store=CampaignEventStore(d / "events.jsonl"),
            initial_current_best=s.current_best, initial_incumbent_stack=list(s.incumbent_stack),
            initial_seen_effective_hashes=s.seen_effective_hashes,
            initial_seen_active_hashes=s.seen_active_hashes, boundary_observer=rec2)
        self.assertFalse(r2.paused)
        self.assertEqual([x.budget_index for x in rec2.seen], [3, 4, 5])
        self.assertEqual(_norm(_jsonl(d0 / "trials.jsonl")), _norm(_jsonl(d / "trials.jsonl")))
        self.assertEqual((d0 / "node" / "train.py").read_text(), (d / "node" / "train.py").read_text())

    def test_pause_at_terminal_boundary_is_refused(self) -> None:
        d = self._dir("terminal")
        with self.assertRaises(BoundaryIntegrityError):
            self._run(d, observer=_Recorder(pause_at={len(TRIALS)}))
        self.assertNotIn("campaign_paused", [e["event_type"] for e in _jsonl(d / "events.jsonl")])

    def test_campaign_pause_outside_the_observer_is_not_a_pause(self) -> None:
        # A CampaignPause raised inside the decision is the worker failing: the harness records the
        # trial failed_invalid and continues. Nothing pauses mid-decision.
        d = self._dir("worker-raise")
        r = self._run(d, observer=_Recorder(), raise_at=3)
        self.assertFalse(r.paused)
        self.assertNotIn("campaign_paused", [e["event_type"] for e in _jsonl(d / "events.jsonl")])
        rows = _jsonl(d / "trials.jsonl")
        self.assertEqual(len(rows), len(TRIALS))
        self.assertEqual(rows[2]["decision"], "failed_invalid")

    def test_other_observer_errors_propagate(self) -> None:
        d = self._dir("observer-error")
        with self.assertRaises(RuntimeError):
            self._run(d, observer=_Recorder(raise_other=True))
        self.assertNotIn("campaign_paused", [e["event_type"] for e in _jsonl(d / "events.jsonl")])

    def test_outstanding_effect_refuses_before_the_observer(self) -> None:
        d = self._dir("late-effect")
        rec = _Recorder(pause_at={2})
        with self.assertRaisesRegex(BoundaryIntegrityError, "work outstanding"):
            self._run(d, observer=rec, event_store=_ExtraEventStore(d / "events.jsonl", at=2))
        self.assertEqual([s.budget_index for s in rec.seen], [1])

    def test_missing_durable_record_refuses_before_the_observer(self) -> None:
        d = self._dir("lost-record")
        rec = _Recorder(pause_at={2})
        with self.assertRaisesRegex(BoundaryIntegrityError, "ledger"):
            self._run(d, observer=rec,
                      event_store=_LedgerDroppingStore(d / "events.jsonl", d / "trials.jsonl", at=2))
        self.assertEqual([s.budget_index for s in rec.seen], [1])

    def test_held_guard_refuses(self) -> None:
        d = self._dir("held-guard")
        guard = C._pending_guard_path(d / "trials.jsonl")

        class _Reacquire(CampaignEventStore):
            def append(inner, event):
                out = CampaignEventStore.append(inner, event)
                if event.event_type == "pending_guard_released" and str(event.trial_id).endswith("001"):
                    guard.write_text('{"trial_id": "ghost"}\n')
                return out

        with self.assertRaisesRegex(BoundaryIntegrityError, "pending guard"):
            self._run(d, observer=_Recorder(), event_store=_Reacquire(d / "events.jsonl"))

    def test_observer_requires_governed_and_callable(self) -> None:
        d = self._dir("ungoverned")
        with self.assertRaises(ValueError):
            self._run(d, observer=_Recorder(), ungoverned=True)
        with self.assertRaises(ValueError):
            self._run(self._dir("not-callable"), observer=object())

    def test_no_frame_inspection_in_the_control_plane(self) -> None:
        text = Path(C.__file__).read_text(encoding="utf-8")
        for needle in ("_getframe", "f_locals", "currentframe", "settrace"):
            self.assertNotIn(needle, text)


if __name__ == "__main__":
    unittest.main()
