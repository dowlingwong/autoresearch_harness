# Independent tier-E review — Paper B D.3c C3 diff rule layer and A0 duplicate switch

**Review date:** 11 December 2026

**Reviewer:** fresh independent tier-E reviewer (did not author the candidate)

**Candidate:** `local-20261211-d3c-c3` @ `3e25782732103c85ebf5114ec830732582b56a7f`

**Original candidate reviewed:** `334327a4c23520595955b8e02294a2b82a91d1d4`

**Unit base:** `c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e` (C1 R4; verified ancestor)

**Remediation delta reviewed:** `334327a4c23520595955b8e02294a2b82a91d1d4..3e25782732103c85ebf5114ec830732582b56a7f`
(`21266713de92a20fdc88dce4029fd2caad35b564`, `3e25782732103c85ebf5114ec830732582b56a7f`)

**Review-only worktree:** `/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-c3-review-20261211`

**Review branch:** `review-20261211-d3c-c3` (created at the exact original candidate tip, then advanced to the exact final tip)

## Structured binding

```json
{
  "schema": "r1_d3c_independent_review_binding/v1",
  "verdict": "ACCEPTED",
  "code_commit": "3e25782732103c85ebf5114ec830732582b56a7f",
  "code_sha256": "43d1eb50457d085a0cf1555667a4157a00188a968d6c73b2ffe275a8c761a174",
  "code_sha256_basis": "sha256 of git diff --binary c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e..3e25782732103c85ebf5114ec830732582b56a7f",
  "base_commit": "c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e",
  "base_tree": "611173b0377ba8f83eceb10ec7e3b867b74323ce",
  "code_tree": "978a32b0ea29cbc245f490732b5f13eb01ba4995",
  "tracked_tree_listing_sha256": "affa2f236eafc8dfa7dd29fa4a1d2453bbece76a0e4725e9a7aba4812f62e86d",
  "tracked_tree_listing_basis": "sha256 of git ls-tree -r 3e25782732103c85ebf5114ec830732582b56a7f",
  "original_candidate_commit": "334327a4c23520595955b8e02294a2b82a91d1d4",
  "remediation_from": "334327a4c23520595955b8e02294a2b82a91d1d4",
  "remediation_commits": [
    "21266713de92a20fdc88dce4029fd2caad35b564",
    "3e25782732103c85ebf5114ec830732582b56a7f"
  ],
  "remediation_diff_sha256": "c7bb2ff031cc543392a469dccf83591b40664a03f41bf0078f5db5b61739785b",
  "remediation_diff_sha256_basis": "sha256 of git diff --binary 334327a4c23520595955b8e02294a2b82a91d1d4..3e25782732103c85ebf5114ec830732582b56a7f",
  "prior_c1_review_commit": "b3eba6d873e3158f593a4cfe8ceab0c54f4755be",
  "prior_c1_review_file_sha256": "7ba79bd45cf59b719a893f9cd81737994acc7272fcc487bcad6e3d128e365ada",
  "authority": {
    "coordinator_ref": "e18b02a990fbb57d062ea5461462da757f1b2998",
    "coordinator_card": "tasks/local/20261210-05-d3c-units.md",
    "coordinator_card_sha256": "83820fa5de60e09d08244d38fa28b0dec4759bf723b47068f06d23bcb4babeae",
    "main_ref": "cddfdf26dfc74c91da8fa438725ad7bc27c1af3c",
    "scoping_memo": "docs/r1/proposals/D3C_SCOPING_MEMO_20261127.md",
    "scoping_memo_sha256": "5eede043f5a563f8897d1eecf2b227d1e87ea072be884177e48ac93fbc0de362",
    "plan": "docs/r1/PLAN.md",
    "plan_sha256": "bbba8e873b6d92c3e00f78d28dd274eadfc41abf84494fb6168594cfce4cd674",
    "plan_row": "R1-D3C-SCOPE-Q1-Q8"
  },
  "file_sha256": {
    "src/autoresearch/trackg/campaign_v2_diff.py": "4d7286dceb2d2b600b8949b690ee449b82faa951d91f2e0f09bf1662ff52708e",
    "src/autoresearch/trackg/controller_v2_diff.py": "86f36c6582b745b5fc5fc0470cf2823ecfc0d6ac6e23422204cb87292552a5f3",
    "src/autoresearch/trackg/diff_support.py": "4e07609b0e0f8f2d8b08c6bbb95161d14001c40199d25bdecdec9844003992a0",
    "src/autoresearch/trackg/runner.py": "41b54939e5bce8b0ae848f56e79d4d10e87c968e223636a59ebd881e489c2063",
    "src/autoresearch/trackg/noise_floor.py": "982c9fd586e0d6b454727962681f678bf82b67a93b17c448d0b665f451c26130",
    "src/autoresearch/trackg/__init__.py": "bd9daf0a15aedae65b99320d95b87c9171e66ac280db004f91e5c127210cbb78",
    "tests/trackg/test_trackg_d3c_c1.py": "54685e0840fa29ad182088dbc4175b022f62b48e110017ccd660779e535cf03c",
    "tests/trackg/test_trackg_d3c_c3.py": "8f85490416de80ba1fd5d744795ca5dbbecd8276d44986ccc7a3dee7763fa7b5"
  },
  "blocking_findings": [],
  "major_findings": [],
  "minor_findings": [
    "C3-m1",
    "C3-m2"
  ],
  "closed_findings": [
    "C3-B0",
    "C3-B1"
  ],
  "tests_run_by_reviewer": false,
  "candidate_edited_by_reviewer": false,
  "root_test_evidence": {
    "focused": {
      "summary": "82 passed in 10.80s",
      "path": "/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-evidence-20261211/c3-registry-focused.log",
      "sha256": "e76d4082f1a5d76bf159bef7ffec6a0a869ce0a877fbb7037d6cc076e0a08aac"
    },
    "matched_base_full": {
      "summary": "92 failed, 917 passed, 39 skipped, 1 deselected, 3 errors in 51.06s",
      "path": "/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-evidence-20261211/c1-r4-full-suite.log",
      "sha256": "50e42aa38e03debc794c31be0e597eef13f25ab2ac92f6ebad2bc90f68222c58"
    },
    "matched_tip_full": {
      "summary": "92 failed, 924 passed, 39 skipped, 1 deselected, 3 errors in 52.33s",
      "path": "/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-evidence-20261211/c3-final-full-suite.log",
      "sha256": "30707aba1720e34aa5784c421d202e81324e4080ffa92f57126611e3870de8bb"
    },
    "full_suite_id_comparison": {
      "summary": "95 base / 95 tip FAILED+ERROR IDs; 0 new, 0 missing",
      "path": "/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-evidence-20261211/c3-final-failure-comparison.json",
      "sha256": "50bf1a657c580491cc185787f66e90f73e71f098b0b629bfa22bf2f34345da15"
    },
    "additional_tip_passes": "7, attributed by root to the C3 tests"
  },
  "trust_boundary_limitations": [
    "execute_duplicates is the A0 no-controller switch; controller composition is refused before runs_root is created.",
    "The C1 trusted-in-process-controller and snapshot limitations accepted in the C1 R4 review are unchanged."
  ],
  "push_performed": true,
  "push_target": "review-20261211-d3c-c3",
  "accepted_push_performed": true,
  "main_push_performed": false
}
```

## Authority and scope

Read the coordinator card from Paper B `origin/coord/coordinator` @
`e18b02a990fbb57d062ea5461462da757f1b2998`
(`tasks/local/20261210-05-d3c-units.md`, SHA-256
`83820fa5de60e09d08244d38fa28b0dec4759bf723b47068f06d23bcb4babeae`),
the D.3c scoping memo from Paper B `origin/main` @
`cddfdf26dfc74c91da8fa438725ad7bc27c1af3c`
(`docs/r1/proposals/D3C_SCOPING_MEMO_20261127.md`, SHA-256
`5eede043f5a563f8897d1eecf2b227d1e87ea072be884177e48ac93fbc0de362`),
and PLAN row `R1-D3C-SCOPE-Q1-Q8` in `docs/r1/PLAN.md` on that same main ref
(full-file SHA-256
`bbba8e873b6d92c3e00f78d28dd274eadfc41abf84494fb6168594cfce4cd674`).
The author selected Q1(a), Q2(b), Q3=12, Q4(a), Q5(a), Q6(a)/(d), Q7(a), and
Q8=150 GPU-h. C3 is the diff rule layer plus the A0 duplicate-execution switch;
it must leave base files and `noise_floor`'s import closure unchanged.

Read the accepted C1 R4 review at `b3eba6d873e3158f593a4cfe8ceab0c54f4755be`
(file SHA-256 `7ba79bd45cf59b719a893f9cd81737994acc7272fcc487bcad6e3d128e365ada`).
Read the complete final cumulative `c9d26a8..3e25782` delta (two paths, 180
insertions and 2 deletions), the complete `334327a..3e25782` remediation delta
(two paths, 26 insertions and 1 deletion), and the full tip versions of the
changed source and test files. I also read the surrounding `diff_support`,
`runner`, `controller_v2_diff`, `selection`, `noise_floor`, and package
initializer to check the runner, snapshot/private-copy, default-path, and
import-closure claims.

No candidate file was edited. I did not run pytest or any test suite, import the
candidate for a runtime probe, read credentials/labels/evaluation data, or contact
any server. The review worktree began at the exact original candidate tip and was
advanced only to the exact final candidate tip. Cumulative and remediation
`git diff --check` runs are clean.

## Summary

**ACCEPTED.** The final tip closes both review concerns. The A0 switch is now
explicitly restricted to the no-controller arm, and repeated-timeout states are
registered in the same registry the A0 runner actually checks. No blocking or
major finding remains at `3e25782732103c85ebf5114ec830732582b56a7f`.

The default path still skips inert and duplicate diffs, now with the disclosed
`rule_layer` ledger fields. A0 with `execute_duplicates=True` executes a detected
duplicate through the unchanged runner while retaining first-state provenance;
inert diffs remain unexecuted. A controller cannot bypass the default duplicate
rule. The protected `diff_support`, `runner`, `noise_floor`, and package
initializer files are byte-unchanged from the C1 R4 base.

Two non-blocking minors remain: the new timeout regression uses a tight 0.1 s
synthetic timeout, and the nested `rule_record` annotation names `Mapping`
without importing it. Neither affects the reviewed runtime behavior.

## Requirement check

| C3 requirement | Result | Evidence / qualification |
|---|---|---|
| Inert maps to `rule_noop`; duplicate maps to `rule_duplicate` | **Pass** | `rule_record` at `campaign_v2_diff.py:470-480`; no-controller ledger binding `815-820`; controller ledger binding `862-869`. |
| Skip display is `one_line/v1` | **Pass** | Inert and default-duplicate records set `skip_display` to `one_line/v1`; A0 duplicate execution sets it to `null`. Tests `test_trackg_d3c_c3.py:51-78`. |
| `execute_duplicates=True` makes A0 execute duplicates | **Pass** | `ExecuteDuplicateStates.check` preserves the real verdict, clears only `duplicate`, and adds `duplicate_executed` (`campaign_v2_diff.py:109-133`). `apply_diff` then writes because the returned verdict is non-duplicate (`diff_support.py:577-593`); the unchanged runner executes (`runner.py:270-277`). Regression `test_trackg_d3c_c3.py:60-70`. |
| Registry and first-state provenance retained | **Pass** | The wrapper subclasses `EvaluatedStates`; inherited `register` uses `setdefault` for state/diff provenance (`diff_support.py:361-387`). Runner registration targets the wrapper (`campaign_v2_diff.py:591-594`; `runner.py:320-325`). Repeated-timeout registration now targets the same `run_evaluated` object (`campaign_v2_diff.py:619-621`). Regressions `test_trackg_d3c_c3.py:60-70,89-101`. |
| Inert still does not run | **Pass** | The wrapper changes only duplicate verdicts. `apply_diff` returns inert before duplicate checking (`diff_support.py:566-575`), and the runner returns unexecuted for any non-applied application (`runner.py:273-277`). Regression `test_trackg_d3c_c3.py:73-78`. |
| Controller cannot bypass the default duplicate rule | **Pass** | With the switch off, C1 preflight and runner share `evaluated`; the controller may request execute, but the runner still returns `not_run_duplicate` (`campaign_v2_diff.py:838-844,878-880`; test `test_trackg_d3c_c3.py:81-86`). The out-of-scope controller+switch composition is refused before `runs.mkdir` (`campaign_v2_diff.py:424-427,440-441`; test `104-108`). |
| No changes to `diff_support` / `runner` / `noise_floor` import closure | **Pass** | The cumulative delta changes only `campaign_v2_diff.py` and the new C3 test. `noise_floor.py:45-48` imports the runner but not the campaign/controller modules; `trackg/__init__.py` imports neither. C3 adds no import. Protected-file diffs are empty. |
| No-controller default behavior preserved except disclosed rule ledger fields | **Pass by inspection** | `execute_duplicates=False` leaves `run_evaluated is evaluated`; the original strictly-better branch, retry behavior, runner source, and append semantics remain. `rule_layer` is added only for inert/duplicate statuses (`campaign_v2_diff.py:444-446,810-832`). |
| C1 snapshot/private-copy integration remains sound | **Pass** | Controller mode cannot enable the A0 switch, so preflight and runner use the same registry. `prepare_e1` still pins incumbent/candidate snapshots (`controller_v2_diff.py:647-716`), and `execute_runner` still verifies and consumes a private pinned copy (`campaign_v2_diff.py:539-568`). The default controller duplicate regression exercises this path. |
| Ledger action matches actual rule/action | **Pass for completed proposal entries** | No-controller action comes from the final attempt's detected duplicate or diff status (`campaign_v2_diff.py:815-820`). Controller duplicates are always skip because the A0 switch is refused (`862-869`). Tests assert both the ledger action and `executed` flag (`test_trackg_d3c_c3.py:51-86,89-101`). |
| Stale `last_duplicate` cannot leak across attempts | **Pass by inspection** | It is reset immediately before every runner attempt, including retries and the baseline (`campaign_v2_diff.py:579-582`), and the no-controller ledger reads it only after the final attempt. |
| Focused regressions cover the contract | **Pass** | Seven C3 tests cover default duplicate skip/display, A0 duplicate execution/provenance, inert refusal, controller bypass refusal, repeated-timeout registry retention, controller-composition refusal, and boolean validation (`test_trackg_d3c_c3.py:51-114`). |

## Closed review findings

### C3-B0 — A0 switch and C1 controller used separate duplicate registries

At `334327a`, `execute_duplicates=True` passed a campaign-local
`ExecuteDuplicateStates` to the runner while C1 `prepare_e1` still received the
original `EvaluatedStates`. In the out-of-scope controller+switch composition,
E1 could therefore miss prior states and omit or misstate the normalized rule
ledger even though the runner wrapper could detect a duplicate.

The root's scope ruling is that A0 is strictly the no-controller arm. The final
tip fails that composition closed before `runs_root` is created
(`campaign_v2_diff.py:424-427,440-441`) and adds a no-directory regression
(`test_trackg_d3c_c3.py:104-108`). **Closed.**

### C3-B1 — repeated-timeout state was registered in the wrong A0 registry

At `21266713`, the repeated-timeout branch manually called
`evaluated.register(...)` (`campaign_v2_diff.py:619`) even though A0 runner checks
used the separate `run_evaluated` wrapper. A new code state that reached
`timeout_repeated` was therefore absent from the A0 wrapper's `by_state`; a later
proposal reaching that state was not labeled `rule_duplicate` and did not retain
the first-state `duplicate_of` provenance.

The final tip registers through `run_evaluated.register(...)`
(`campaign_v2_diff.py:619-621`). The new regression forces two provisional
timeouts, then proposes the same state under A0 and asserts an executed
`rule_duplicate` with `duplicate_of == "s001_r1"`
(`test_trackg_d3c_c3.py:89-101`). **Closed.**

## Non-blocking minors

### C3-m1 — timeout regression uses a tight synthetic timeout

`test_trackg_d3c_c3.py:90` sets `provisional_timeout_seconds=0.1`. The existing
equivalent repeated-timeout campaign regression uses 0.5 s
(`tests/trackg/test_trackg_campaign_v2_diff.py:90-104`). The final focused and
full-suite runs passed, but matching the existing 0.5 s fixture would reduce
load-related flakiness. This does not affect production behavior or the verdict.

### C3-m2 — `Mapping` annotation is not imported

The nested `rule_record` annotation at `campaign_v2_diff.py:470` names
`Mapping[str, Any]`, but the module imports only `Any`, `Callable`, and
`Sequence` from `typing`. `from __future__ import annotations` prevents a
runtime `NameError`, so the reviewed tests are unaffected. Importing `Mapping`
(or using a built-in mapping annotation) would avoid static/introspection
failures. This is a code-hygiene minor, not a contract defect.

## Root-attributed test evidence (not rerun by this reviewer)

The root reported and preserved logs for the exact final tip:

- Focused C1+C3+campaign: **82 passed**. The preserved log records **10.80 s**;
  SHA-256 `e76d4082f1a5d76bf159bef7ffec6a0a869ce0a877fbb7037d6cc076e0a08aac`.
- Matched C1 R4 base full suite: **92 failed, 917 passed, 39 skipped, 1 deselected,
  3 errors in 51.06 s**; log SHA-256
  `50e42aa38e03debc794c31be0e597eef13f25ab2ac92f6ebad2bc90f68222c58`.
- Final tip full suite: **92 failed, 924 passed, 39 skipped, 1 deselected, 3 errors
  in 52.33 s**; log SHA-256
  `30707aba1720e34aa5784c421d202e81324e4080ffa92f57126611e3870de8bb`.
- Exact FAILED/ERROR ID comparison: **95 base / 95 tip; 0 new, 0 missing**;
  comparison SHA-256
  `50bf1a657c580491cc185787f66e90f73e71f098b0b629bfa22bf2f34345da15`.
- The **7 additional tip passes** are attributed by root to the seven C3 tests.

These results are attributed to root and are not presented as reviewer-run
evidence. The ACCEPTED verdict rests on the code audit, closure of C3-B0/C3-B1,
and the exact-tip matched failure-ID comparison.

## Disposition

**ACCEPTED** at `3e25782732103c85ebf5114ec830732582b56a7f`. No blocking or major
finding remains. C3-m1 and C3-m2 are non-blocking follow-ups. This review-only
branch is committed and pushed as `review-20261211-d3c-c3`; no main push or
candidate edit is performed.
