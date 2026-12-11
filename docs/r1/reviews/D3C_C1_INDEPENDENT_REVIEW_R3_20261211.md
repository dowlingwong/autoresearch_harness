# Independent tier-E review R3 — Paper B D.3c C1 controller hooks

**Review date:** 11 December 2026

**Reviewer:** fresh independent tier-E reviewer (did not author the candidate)

**Candidate:** `local-20261211-d3c-c1` @ `dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3`

**Original base:** `cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98` (verified ancestor and merge base)

**Remediation delta reviewed:** `fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e..dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3`

**Exact final fix reviewed:** `fd6efff0010afd3311fb4536ae7eef57b022fa21..dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3`

**Prior reviews:** R1 `95581bca6ae526494ebe5e15242645d0e5d921d1`; R2 `7254ba578a8a76cdc372c89bfb437bbac20fad86`

**Review-only worktree:** `/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-c1-review-r3-20261211`

**Review branch:** `review-20261211-d3c-c1-r3` (created at the exact candidate tip)

## Structured binding

```json
{
  "schema": "r1_d3c_independent_review_binding/v1",
  "verdict": "NOT ACCEPTED",
  "code_commit": "dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3",
  "code_sha256": "76813aa90c1a3f1945ad86f92c787716fb3eb6977f0279eeb34c5a9a4d7ab6d6",
  "code_sha256_basis": "sha256 of git diff --binary cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98..dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3",
  "base_commit": "cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98",
  "base_tree": "45036e7d66ae1b729e1110951830c6523d1ce937",
  "code_tree": "26bc4ba645b9153ec22f5b1e5f4f6106c45d8d9e",
  "tracked_tree_listing_sha256": "6721c3234538aa6184d5df258c57921daa0d52e0fd4489a627e09b32c8aa318f",
  "tracked_tree_listing_basis": "sha256 of git ls-tree -r dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3",
  "remediation_from": "fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e",
  "remediation_diff_sha256": "839c4ebe918ea8afbc077e8fac311e5a00657f8209d3ddaec5a6834e93063f40",
  "remediation_diff_sha256_basis": "sha256 of git diff --binary fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e..dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3",
  "final_fix_from": "fd6efff0010afd3311fb4536ae7eef57b022fa21",
  "final_fix_diff_sha256": "f44a4e6b4db9f7a1d7054bd95f59d5dcbc7cb9289fb8431523167c019eab63ee",
  "final_fix_diff_sha256_basis": "sha256 of git diff --binary fd6efff0010afd3311fb4536ae7eef57b022fa21..dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3",
  "prior_review_commit": "95581bca6ae526494ebe5e15242645d0e5d921d1",
  "prior_review_file_sha256": "a6cbd16f0050f566a1dbd795990605674feb3f375e63f0449fdeba43f85ab8ae",
  "prior_r2_review_commit": "7254ba578a8a76cdc372c89bfb437bbac20fad86",
  "prior_r2_review_file_sha256": "6addec88c753b9ea8dd6653b9f83ece700feea8e97a4a3bff22879952ba0d2b0",
  "file_sha256": {
    "src/autoresearch/trackg/controller_v2_diff.py": "352e4894e7d8a311a60a22638996222c1d7ac473a4b404fd72e8527242d93e17",
    "src/autoresearch/trackg/campaign_v2_diff.py": "c9874f9ed32a8aec5ea52cdfbcadaf6195fe5fd811a2ced854639048d574ee22",
    "tests/trackg/test_trackg_d3c_c1.py": "0008995e3cb8784269bf7d9f69966ebe6b0e42a6042d674f881566bfe1772ca0"
  },
  "blocking_findings": ["R3-B1", "R3-B2"],
  "major_findings": [],
  "minor_findings": ["R3-m1"],
  "tests_run_by_reviewer": false,
  "root_remediated_tip_test_evidence": {
    "c1_focused": "56 passed in 5.09s",
    "broader_focused": "166 passed, 2 skipped, 3 deselected in 11.04s",
    "matched_base_full": "91 failed, 859 passed, 39 skipped, 1 deselected, 3 errors in 44.26s",
    "tip_full": "92 failed, 914 passed, 39 skipped, 1 deselected, 3 errors in 51.37s",
    "full_suite_id_comparison": "94 base / 95 tip; apparent extra artifact-report failure attributed by root to a pre-existing untracked generated paper/tables/artifact_completeness_report.txt in the base scratch checkout, not code"
  },
  "trust_boundary_limitations": [
    "Deliberate callback/worker mutators against runner work trees or baseline snapshots are outside C1's trusted-adapter boundary and belong to runner/isolation hardening and real-worker smoke.",
    "Escaping symlinks, including external data links, are rejected before the baseline worker; target kits requiring such links need runner-side materialization before D.3c smoke."
  ],
  "push_performed": false,
  "accepted_push_performed": false
}
```

## Authority and scope

Read the coordinator card from Paper B `origin/coord/coordinator` @
`59c40828ff3371d6fa56e33714d584128a03e73b`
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
Q8=150 GPU-h. C1 is the engine-file controller hook and must leave base files and
`noise_floor`'s import closure unchanged.

Read both complete prior NOT ACCEPTED reviews and verified their file hashes
above. Read the complete cumulative base-to-tip delta (three paths, 1,842
insertions and 20 deletions), the complete remediation delta (three paths, 461
insertions and 55 deletions), and the exact final fix (three paths, 6 insertions
and 5 deletions). I also read the surrounding `runner`, `diff_support`,
`isolation`, `manager_v2_diff`, `proposal_v2_diff`, `selection`, `noise_floor`,
package initializer, existing synthetic node fixture, and the T1 port policy.

No candidate file was edited. I did not run pytest or any test suite, import the
candidate for a runtime probe, read credentials/labels/evaluation data, or contact
any server. Cumulative, remediation, and final-fix `git diff --check` runs are
clean. The review worktree began at the exact candidate tip.

## Summary

The final fix correctly changes `VerifyResult` plan validation to
`c1,i1,c2,i2` pair/seed order and initializes `best` before baseline STOP
reporting. The broader remediation closes the original live-incumbent exposure,
recursively freezes JSON, verifies the E1 evidence snapshots, pins and compares
the runner-produced candidate, carries an expected complete-tree incumbent digest
across baseline/keeps, anchors the accepted E1 decision payload, rejects escaping
symlinks and hardlinked regular files, and wraps ordinary verify aborts in one
STOP writer.

The candidate is nevertheless **not accepted**. Two C1 contract failures remain:
the E2 context/private accepted decision is reused and rebound across the
E2-to-keep boundary, and a post-run snapshot verification error discards an
already-executed run record and its actual worker charge. Deliberate mutator
races against runner work trees are disclosed below as an explicit trusted-adapter
limitation, not as a C1 blocker under the root's scope ruling.

## Requirement check

| C1 requirement | Result | Evidence / qualification |
|---|---|---|
| E1 after parse/apply-check, before execution | **Pass** | `campaign_v2_diff.py:756-789`; order test `test_trackg_d3c_c1.py:117-162`. |
| Execute/skip; skip costs manager call and no candidate worker | **Pass** | Manager charge `campaign_v2_diff.py:716`; skip branch `781-782`; test `165-182`. Baseline remains charged. |
| E2/keep use the same E1 forecast through an injected keep rule | **Fail** | The forecast is frozen and the E1 payload digest is anchored, but the same mutable `E2Context`/accepted decision object reaches keep and is not revalidated against a retained canonical digest (R3-B1). |
| KG verify r=2 candidate/incumbent pairs on declared seeds | **Pass** | Final indexing fix `controller_v2_diff.py:332-359`; campaign plan/execution `campaign_v2_diff.py:600-672`; test `185-220`. |
| Exactly four charged verify runs; no retry; complete infrastructure STOP | **Partial** | Completed verify and outcome-classified loss are correct. A post-run verification exception loses the executed record/charge (R3-B2). |
| No-controller behavior and ledger shape unchanged | **Pass by inspection** | Original branch retained at `campaign_v2_diff.py:735-751`; counters/keys guarded by `controller is not None`; default `source_snapshot=None` uses the original runner call. Root focused evidence below. |
| Stay out of `noise_floor` import closure | **Pass** | `noise_floor.py:45-48` and `trackg/__init__.py` do not import either new module; candidate subprocess regression at `test_trackg_d3c_c1.py:800-804`. |
| Malformed contracts fail closed | **Partial** | Actions, charges, seeds, non-finite values, plan/record binding, and per-callback mutation are checked. Cross-callback rebinding and controller-defined decision serialization remain (R3-B1). |
| Private snapshots and symlink/hardlink policy | **Pass within stated trust boundary** | Complete manifests include uncovered/new files and modes; escaping links and hardlinks are refused before baseline. Deliberate post-snapshot mutators are a runner/isolation limitation. |

## R1/R2 closure check

| Prior finding | R3 result | Evidence / qualification |
|---|---|---|
| R1 M1 — live incumbent exposed to E1 | **Closed for C1 callbacks** | E1 receives `sNNN_e1/incumbent`; provisional/verify runs consume a private verified copy (`controller_v2_diff.py:636-637`; `campaign_v2_diff.py:487-511`). Deliberate mutator races are outside the root-ruled C1 trust boundary. |
| R1 M2 — shallow/mutable E1 forecast | **Partial** | Nested JSON is frozen and the accepted E1 copy/hash is anchored (`campaign_v2_diff.py:774-780`), but that accepted object is exposed in the shared E2 context and can be rebound before keep (R3-B1). |
| R1 M3 — mutate-then-rebind callback context | **Partial** | `ask_controller` has pre/post checks per callback (`campaign_v2_diff.py:464-485`), but no canonical digest is carried from E2 to keep and controller-defined `to_dict()` runs after the check (R3-B1). |
| R1 M4 — mutable/unverified retained candidate | **Closed within trust boundary** | E1 evidence and runner-produced candidate are pinned and compared (`campaign_v2_diff.py:797-809`); callback tamper tests cover existing/new uncovered files. Deliberate worker mutators remain a runner/isolation limitation. |
| R1 M5 — sparse verify infrastructure STOP | **Partial** | `run_verify` now records one full step for ordinary aborts (`campaign_v2_diff.py:568-586`), but post-run verification can erase the just-executed result before it is recorded/charged (R3-B2). |
| R1 m1 — `VerifyResult` plan/record binding | **Closed** | Canonical IDs, pair/seed/role order, charged/executed flags, record seeds, outcome kinds, and values are checked (`controller_v2_diff.py:317-371`), with the final pair-index correction. |
| R1 m2 — unordered verify seeds | **Closed** | Both campaign declarations and direct `VerifyResult` construction require list/tuple (`controller_v2_diff.py:318-324,444-453`). |
| R2-B1 — promoted state not pinned | **Closed within trust boundary** | Runner `code` is pinned and must equal the E1 candidate digest; kept promotions become the next expected tree (`campaign_v2_diff.py:797-809,859-866`). Baseline/worker deliberate mutation is disclosed as a trust-boundary limitation. |
| R2-B2 — escaping symlink referents | **Closed by fail-closed policy** | Escaping symlinks and hardlinked regular files are refused (`controller_v2_diff.py:487-512`); external-data-link regression stops before baseline (`test_trackg_d3c_c1.py:670-685`). |
| R2-M1 — accepted E1 digest recomputed | **Partial** | The accepted copy/hash is now anchored, but the copy is shared with E2/keep and not rechecked at the later boundary (R3-B1). |
| R2-M2 — verify STOP only for anticipated exceptions | **Partial** | The outer wrapper catches every ordinary `Exception` once, but cannot preserve a result that `execute_runner` discards during post-run verification (R3-B2). |
| R2-m1 — direct unordered `VerifyResult` seeds | **Closed** | Ordered list/tuple required and regression at `test_trackg_d3c_c1.py:793-797`. |

## Findings

### R3-B1 (blocking) — E2 and keep do not receive fresh canonically bound context/decision state

**Where.**

- `E2Context.__post_init__` checks the E1 decision digest only when the context is
  constructed (`controller_v2_diff.py:394-402`).
- `ask_controller` computes a fresh pre-call hash for each individual callback
  and compares only that callback's post-call hash (`campaign_v2_diff.py:464-485`).
  It has no expected digest from the preceding accepted phase.
- E1 is canonicalized into a private base `D3CDecision` (`campaign_v2_diff.py:774-780`),
  but E2 and keep decisions are not.
- The same `e2_context` and `accepted_e1_decision` are passed to E2 and then keep
  (`campaign_v2_diff.py:819-829,855-858`). The test suite explicitly asserts this
  aliasing: `assert keep.contexts[0] is e2` (`test_trackg_d3c_c1.py:161`).
- After `ask_controller` returns, the campaign invokes the controller-returned
  object's `to_dict()` (`campaign_v2_diff.py:829,849,858`). Validation uses
  `isinstance(decision, D3CDecision)` (`controller_v2_diff.py:462-476`), so a
  subclass or instance-level method override is accepted.

**Concrete path.**

1. `decide_e2` returns a `D3CDecision` subclass (or an instance with an
   overridden `to_dict`) whose serialization replaces
   `context.e1_decision.forecast` via `object.__setattr__` and then returns an
   otherwise normal record.
2. `ask_controller` has already completed its context-hash and snapshot checks.
   The mutation occurs in the subsequent `e2_decision.to_dict()` call at line 829,
   outside that check.
3. Keep is called with the same context. Its `ask_controller` computes `before`
   from the already-mutated context, so the mutation becomes the new baseline.
   `E2Context.__post_init__` is not rerun and the retained
   `e1_decision_hash` is not compared with the decision's current payload hash.
4. Keep can therefore consume a different forecast/outcome from the one recorded
   in `control.e1`, while returning an `input_hash` that validly binds the
   mutated context. The same uncanonicalized `to_dict()` path can report a
   different keep action in the ledger from the action used for promotion.

A retained-reference/background mutation between the E2 post-check and keep has
the same effect. This is not closed by recursive `MappingProxyType` freezing:
the candidate's own mutate-then-rebind tests use `object.__setattr__` on frozen
objects, and no canonical copy/digest is rechecked at the later boundary.

**Impact.** Breaks the C1 requirement that E2/keep use the same accepted E1
forecast and can make the in-memory decision chain diverge from the immutable
ledger record. It also leaves controller-defined code execution after contract
validation.

**Required fix.** Canonicalize every E1/E2/keep result into a private base
`D3CDecision` inside the validated boundary and serialize only that canonical
object. Give each callback a fresh immutable context (or a private canonical copy
plus a retained expected digest), carry the accepted E2 digest forward, and reject
any decision/context mismatch before keep or promotion. Add regressions for a
`to_dict` side effect, an `object.__setattr__` change between E2 and keep, and a
keep decision whose overridden serialization disagrees with its action.

### R3-B2 (blocking) — Post-run verification failure loses the executed run record and actual charge

**Where.**

- `execute_runner` calls the runner and only then verifies the private execution
  copy and source snapshot before returning the `RunResult`
  (`campaign_v2_diff.py:503-507`).
- The provisional caller appends `manager_view(result.record)` and increments
  `worker_runs_used` only after `execute_runner` returns
  (`campaign_v2_diff.py:523-532`).
- The verify caller likewise appends `meta["runs"]` and increments both
  `worker_runs_used` and `meta["charged_worker_runs"]` only after return
  (`campaign_v2_diff.py:625-642`).
- `TreeSnapshot.verify()` can raise after a completed run for an accidental
  source/execution-tree change or normalized filesystem error
  (`controller_v2_diff.py:537-545`).

**Concrete path.** A runner completes and writes `<run_id>/run_record.json`, but
`execution.verify()` or `source_snapshot.verify()` then raises. The exception
leaves `execute_runner` before the result is returned. On the provisional path,
the STOP entry has no provisional run record and its budget omits that worker
execution. On the verify path, the STOP's `verify.runs` and
`charged_worker_runs` omit the completed attempt even though the worker ran.
The outer `run_verify` wrapper can only record the entry as it exists at that
point (`campaign_v2_diff.py:568-586`).

The existing `test_source_snapshot_is_reverified_after_private_copy_and_run`
(`test_trackg_d3c_c1.py:704-724`) exercises the raising path but asserts only the
STOP and forecast, not the missing run/charge. The unexpected-exception test
(`727-750`) raises before a verify worker executes, so it does not cover this
case.

**Impact.** A complete STOP must retain the actual executed scene and accounting.
Here the evidence exists on disk but is absent from the campaign ledger, and the
reported charge undercounts a real worker run. This leaves R1 M5/R2 M2 only
partially closed.

**Required fix.** Separate runner completion/accounting from post-run snapshot
verification. Capture and append the returned record and increment the actual
charge exactly once before a verification failure can discard it, or pass a
completion callback into `execute_runner`. On post-run failure, include the
completed `RunResult`, its executed flag, and the correct provisional/verify
charge in the single STOP. Add provisional and verify regressions where the
runner succeeds and post-run verification then raises, asserting the run record,
`worker_runs_used`, `charged_worker_runs`, and one complete STOP line.

### R3-m1 (minor) — `pin_tree` accepts a symlink as the tree root without hashing its contents

`_tree_manifest` calls `root.is_dir()` (which follows a root symlink) and then
`visit(root, "")`; `lstat` classifies that root as a symlink, records only its
target/mode, and never traverses the referent (`controller_v2_diff.py:479-515`).
A symlink root therefore receives a digest for the link, not the complete tree.
Current campaign-created roots are ordinary directories, and replacing one with
a symlink is within the deliberate-mutator limitation, so this is non-blocking
for C1. The helper should nevertheless reject a symlink root with `lstat` and add
a direct regression if its complete-tree contract is public.

## Explicit trust-boundary limitation (not a C1 blocker)

Per the root's scope ruling, `D3CController` and `D3CKeepRule` are trusted
in-process Paper B adapter code, not adversarial plugins. C1 does not provide OS
sandboxing against a callback or worker deliberately spawning mutators or
rewriting its own run tree. Two residual paths are therefore disclosed but not
used for this verdict:

- `WorkingCopyRunner.prepare` makes a second mutable copy at
  `<runs_root>/<run_id>/work` (`runner.py:194-203`) after `execute_runner` has
  pinned its private temporary source. A deliberate mutator can change an
  editable/uncovered file after the `code` snapshot and restore it before
  post-checks; the promoted `code` digest can remain correct while the executed
  bytes differ. This belongs to runner/isolation hardening and real-worker smoke.
- The baseline uses the live kit as its runner source, and the post-run
  `base_result.code_dir` pin (`campaign_v2_diff.py:684-696`) is not compared with
  the pre-run kit pin. A deliberate unisolated baseline worker can modify its
  sibling `code` tree before that pin. This too is a runner/isolation trust-boundary
  issue, not a C1 callback-contract blocker under the ruling.

The symlink policy is fail-closed: an escaping `data` link is rejected before the
baseline worker. Because the T1 port policy expects `data` to be an external link
(`tests/trackg/port_support.py:150-151`), runner-side materialization or an
equivalent reviewed policy is required before a real D.3c smoke.

## Checks that passed by inspection

- **Exact target and hygiene.** Candidate tip, base, merge base, trees, cumulative
  delta, remediation delta, and final-fix parentage are as bound above; all three
  diffs pass `git diff --check`.
- **Recursive JSON and E1 payload anchoring.** Nested mappings/lists are frozen,
  non-finite/non-JSON values are refused, and the accepted E1 decision is copied
  and hashed once (`controller_v2_diff.py:75-111,192-216`;
  `campaign_v2_diff.py:774-780`). R3-B1 concerns the later E2/keep boundary.
- **Promoted candidate binding.** The runner-produced `code` tree is pinned and
  must match the E1 candidate complete-tree digest before E2
  (`campaign_v2_diff.py:797-809`); keep re-verifies it before promotion
  (`859-866`).
- **Cross-step incumbent digest.** Baseline and kept promotions establish the
  expected complete-tree digest; the next loop and E1 preflight verify it
  (`campaign_v2_diff.py:694-714,757-763`).
- **Completed verify and seed order.** The final fix uses the pair index for the
  declared seed and role index for candidate/incumbent. Four planned runs are
  charged, candidate runs receive the diff, incumbent runs do not, and verify
  bypasses the infrastructure retry loop (`campaign_v2_diff.py:600-672`).
- **No-controller shape.** New counters and ledger keys are guarded by
  `controller is not None`; the old strictly-better branch is retained and no
  E1 preflight directory is created on the default path.
- **Import closure.** Static imports do not connect `noise_floor` to
  `campaign_v2_diff` or `controller_v2_diff`; the new module is outside that
  closure. The candidate's subprocess assertion was not run by this reviewer.

## Root-attributed test evidence (not rerun by this reviewer)

The coordinator/root reported:

- C1-focused: **56 passed in 5.09 s**.
- Broader focused: **166 passed, 2 skipped, 3 deselected in 11.04 s**. The three
  deselections are the known macOS affinity/dependency environment cases.
- Matched base full suite: **91 failed, 859 passed, 39 skipped, 1 deselected,
  3 errors in 44.26 s**. The sole deselection is the pre-existing hanging
  `test_elapsed_time_beyond_the_timeout_is_a_timeout_even_after_a_normal_exit`.
- Tip full suite: **92 failed, 914 passed, 39 skipped, 1 deselected, 3 errors in
  51.37 s**.
- Full-suite failure-ID comparison: **94 base / 95 tip**. The one apparent new ID,
  `tests/test_artifact_completeness_and_manifest.py::TestCompletenessCLI::test_checked_in_report_contains_all_plan_campaigns`,
  was investigated by root: the base scratch checkout contained a pre-existing
  untracked generated `paper/tables/artifact_completeness_report.txt` from
  earlier aborted suite runs, while the tip did not at that point. Root
  attributes this to test-environment artifact state, not candidate code, and
  will remove generated reports and rerun matched suites at the final remediation
  tip.

These results are attributed to root and are not presented as reviewer-run
evidence. The NOT ACCEPTED verdict rests on R3-B1 and R3-B2, not on a test-count
difference.

## Disposition

**NOT ACCEPTED.** Remediate R3-B1 and R3-B2, add the named regressions, and submit
a new exact tip for independent re-review. R3-m1 should be fixed or explicitly
dispositioned. No accepted binding is published and no accepted push is performed.
