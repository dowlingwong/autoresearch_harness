# Independent tier-E review R4 — Paper B D.3c C1 controller hooks

**Review date:** 11 December 2026

**Reviewer:** fresh independent tier-E reviewer (did not author the candidate)

**Candidate:** `local-20261211-d3c-c1` @ `c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e`

**Original base:** `cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98` (verified ancestor)

**Remediation delta reviewed:** `dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3..c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e`

**Prior reviews:** R1 `95581bca6ae526494ebe5e15242645d0e5d921d1`; R2 `7254ba578a8a76cdc372c89bfb437bbac20fad86`; R3 review branch `e2aeee78b0e6c484a420477a55ff9857e66ef15b`, review-file SHA-256 `60d95610aa4dcc96a9c36def8d2440b0e74fdd8322949eee5bc5311ba9583cc8`.

**Review-only worktree:** `/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-c1-review-r4-20261211`

**Review branch:** `review-20261211-d3c-c1-r4` (created at the exact candidate tip)

## Structured binding

```json
{
  "schema": "r1_d3c_independent_review_binding/v1",
  "verdict": "ACCEPTED",
  "code_commit": "c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e",
  "code_sha256": "c80caa74c0d027b4aa191008036643fbf3fb45ef4e3ea0263c2edc5fba744a0a",
  "code_sha256_basis": "sha256 of git diff --binary cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98..c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e",
  "base_commit": "cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98",
  "base_tree": "45036e7d66ae1b729e1110951830c6523d1ce937",
  "code_tree": "611173b0377ba8f83eceb10ec7e3b867b74323ce",
  "tracked_tree_listing_sha256": "7ab8d2d13edf425df7572ce7c51bd91eb738a6a3c6479aa548b3979126ca042a",
  "tracked_tree_listing_basis": "sha256 of git ls-tree -r c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e",
  "remediation_from": "dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3",
  "remediation_diff_sha256": "a1ed487fc6f344ad69dd9e1e337d45e8573abda75aee232e58b4df7e79e4bf29",
  "remediation_diff_sha256_basis": "sha256 of git diff --binary dfdbff8445bf9f21c5a1d3e995b7b117a84df1c3..c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e",
  "prior_review_commit": "95581bca6ae526494ebe5e15242645d0e5d921d1",
  "prior_review_file_sha256": "a6cbd16f0050f566a1dbd795990605674feb3f375e63f0449fdeba43f85ab8ae",
  "prior_r2_review_commit": "7254ba578a8a76cdc372c89bfb437bbac20fad86",
  "prior_r2_review_file_sha256": "6addec88c753b9ea8dd6653b9f83ece700feea8e97a4a3bff22879952ba0d2b0",
  "prior_r3_review_commit": "e2aeee78b0e6c484a420477a55ff9857e66ef15b",
  "prior_r3_review_file_sha256": "60d95610aa4dcc96a9c36def8d2440b0e74fdd8322949eee5bc5311ba9583cc8",
  "file_sha256": {
    "src/autoresearch/trackg/controller_v2_diff.py": "86f36c6582b745b5fc5fc0470cf2823ecfc0d6ac6e23422204cb87292552a5f3",
    "src/autoresearch/trackg/campaign_v2_diff.py": "e8c12f0922cc4476d15c71b0d2aac647213680ae400a4d3447c35579826a2870",
    "tests/trackg/test_trackg_d3c_c1.py": "54685e0840fa29ad182088dbc4175b022f62b48e110017ccd660779e535cf03c"
  },
  "blocking_findings": [],
  "major_findings": [],
  "minor_findings": ["R3-m1"],
  "closed_r3_findings": ["R3-B1", "R3-B2"],
  "tests_run_by_reviewer": false,
  "candidate_edited_by_reviewer": false,
  "root_remediated_tip_test_evidence": {
    "c1_focused": "59 passed in 5.66s",
    "broader_focused": "169 passed, 2 skipped, 3 known environment deselections in 11.55s",
    "matched_base_full": "92 failed, 858 passed, 39 skipped, 1 deselected, 3 errors in 46.36s",
    "tip_full": "92 failed, 917 passed, 39 skipped, 1 deselected, 3 errors in 51.06s",
    "full_suite_id_comparison": "95 base / 95 tip FAILED+ERROR IDs; 0 new, 0 missing",
    "additional_tip_passes": "59, attributed by root to the C1 tests",
    "full_suite_deselection": "sole documented pre-existing macOS hang"
  },
  "trust_boundary_limitations": [
    "D3CController and D3CKeepRule are trusted in-process adapters; C1 is not an OS sandbox against deliberately spawned mutators or worker self-tampering.",
    "Escaping symlinks, including external data links, are refused before the baseline worker; target kits requiring such links need runner-side materialization before a real D.3c smoke."
  ],
  "push_performed": true,
  "push_target": "review-20261211-d3c-c1-r4",
  "accepted_push_performed": true,
  "main_push_performed": false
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

Read the complete R1, R2 and R3 reviews and verified their file hashes above. Read
the complete `dfdbff8..c9d26a8` remediation delta (three paths, 190 insertions and
23 deletions), the complete cumulative `cbf7a003..c9d26a8` delta (three paths, 2,010
insertions and 21 deletions), and the full tip versions of the changed source and
test files. I also read the surrounding `runner`, `selection`, `proposal_v2_diff`,
`noise_floor`, and package initializer to check the no-controller and import-closure
claims.

No candidate file was edited. I did not run pytest or any test suite, import the
candidate for a runtime probe, read credentials/labels/evaluation data, or contact
any server. The review worktree began at the exact candidate tip. Cumulative and
remediation `git diff --check` runs are clean.

## Summary

**ACCEPTED.** R3-B1 and R3-B2 are closed at the reviewed tip. Every E1, E2,
after-verify E2, and keep callback now receives a freshly reconstructed callback
context with no shared nested JSON or private canonical decision object. Returned
decisions are reconstructed as private base `D3CDecision` instances inside the
validated boundary; only those base instances reach `to_dict`, the ledger, or
promotion logic. Keep receives a new E2 clone. Runner results and actual executed
charges are captured by `on_result` before post-run snapshot verification on the
baseline/provisional and verify paths, so a post-run verification failure retains
the completed run evidence and accounting in one STOP.

No new blocking or major finding was found. The carried R3-m1 root-symlink
limitation remains minor and is outside the campaign-created ordinary-directory
path. Acceptance is within the explicit trusted-in-process-controller boundary.

## Requirement check

| C1 requirement | Result | Evidence / qualification |
|---|---|---|
| E1 after parse/apply-check, before execution | **Pass** | `campaign_v2_diff.py:781-798`; ordering regression `test_trackg_d3c_c1.py:117-164`. |
| Execute/skip; skip costs manager call and no candidate worker | **Pass** | Manager charge `campaign_v2_diff.py:741`; skip branch `806-808`; test `167-184`. Baseline remains charged. |
| E2/keep use the same E1 forecast through an injected keep rule | **Pass** | Private accepted E1 copy/hash `campaign_v2_diff.py:799-805`; fresh E2/keep clones `851-883`; clone constructors `controller_v2_diff.py:436-503`; tests `117-164,637-691`. |
| KG verify r=2 candidate/incumbent pairs on declared seeds | **Pass** | Plan/execution `campaign_v2_diff.py:618-699`; binding validation `controller_v2_diff.py:319-379`; test `187-222`. |
| Exactly four charged verify runs; no retry; complete infrastructure STOP | **Pass** | Verify bypasses the retry loop; capture precedes post-run verification `campaign_v2_diff.py:643-667`; single STOP writer `586-604`; tests `225-253,769-820`. |
| No-controller behavior and ledger shape unchanged | **Pass by inspection** | Original branch `campaign_v2_diff.py:760-776`; original append semantics `427-431`; default `source_snapshot=None` runner call `496-501`; test `256-264`. |
| Stay out of `noise_floor` import closure | **Pass** | `noise_floor.py:45-48` imports neither changed module; `trackg/__init__.py` imports neither; cumulative delta changes no base/import-closure file. Candidate subprocess regression at `test_trackg_d3c_c1.py:870-874` was not rerun by this reviewer. |
| Malformed contracts fail closed | **Pass within C1 boundary** | Actions, charges, ordered seeds, finite values, plan/record binding, callback context digests, and private decision-copy digests are checked. Deliberate in-process monkey-patching is outside the stated trust boundary. |
| Private snapshots and symlink/hardlink policy | **Pass within stated trust boundary** | Complete manifests include uncovered/new files and modes; escaping symlinks and hardlinks are refused before baseline. Deliberate post-snapshot mutators remain a runner/isolation limitation. |

## R3-B1 closure

**Where.**

- `ask_controller` records the private context digest, constructs a callback-owned
  clone, invokes the callback, verifies both callback and private context digests,
  validates the returned `input_hash`, and reconstructs a private base decision
  before returning it (`campaign_v2_diff.py:464-491`).
- `clone_budget`, `clone_decision`, `clone_verify_pair`, `clone_verify_result`,
  `clone_e1_context`, and `clone_e2_context` recursively copy all JSON and rebuild
  the dataclass graph (`controller_v2_diff.py:436-503`). Paths and scalar values are
  immutable; `DiffProposal`, budgets, decisions, E1/E2 contexts, verify pairs, and
  verify results are fresh objects.
- The accepted E1 decision is copied again into a private canonical base object and
  its payload hash is computed once (`campaign_v2_diff.py:799-805`). E2 and keep
  consume that private object, never the callback-retained returned object.
- The first E2, after-verify E2, and keep each pass through `ask_controller`, so
  each receives a new clone (`campaign_v2_diff.py:851-883`). The private E2 context
  used to build the keep clone is not the object retained by the E2 callback.
- All ledger writes call `to_dict` on the private base decision returned by
  `ask_controller` (`campaign_v2_diff.py:854,874,883`). A returned subclass's
  overridden `to_dict` is therefore not used. The clone/payload-hash comparison
  also rejects a returned object whose canonical payload changes during copying.

**Regressions.** The tip changes the aliasing assertions to require distinct E1/E2
and E2/keep objects with equal input hashes (`test_trackg_d3c_c1.py:156-163`), and
adds retained-E1 and retained-E2 clone mutation regressions (`657-691`). The prior
accepted-decision mutation regression remains (`637-654`). The two explicit
overridden-serialization regressions named in R3 are not separate test cases;
closure of that path is by direct inspection of the base-class clone and by the
existing malformed/mutation suite. This is a non-blocking test-coverage note, not
an open contract defect.

## R3-B2 closure

**Where.**

- `execute_runner` invokes `on_result` immediately after the runner returns and
  before `execution.verify()` or `source_snapshot.verify()`
  (`campaign_v2_diff.py:493-522`). The no-snapshot branch also invokes it before
  return, which covers the charged baseline.
- The provisional/baseline capture appends `manager_view(result.record)` and
  increments `worker_runs_used` exactly once when `executed` is true
  (`campaign_v2_diff.py:534-550`). The no-controller path retains its original
  post-return append.
- The verify capture appends the role/pair/seed-bound record and increments both
  `worker_runs_used` and `meta["charged_worker_runs"]` exactly once before
  post-run verification (`campaign_v2_diff.py:643-667`).
- If post-run verification then raises, the provisional caller writes the complete
  controller STOP (`816-821`), or the verify single-writer wrapper writes one
  complete STOP (`586-604,661-666`). The already-captured record and actual charge
  are present in the STOP's `runs`/`verify.runs` and `budget`/verify charge fields.

**Regressions.** The provisional post-run source-tamper test now asserts the
retained `s001` record, executed flag, and `worker_runs_used == 2`
(`test_trackg_d3c_c1.py:743-766`). The new verify post-run source-tamper test
asserts the retained first verify record, `worker_runs_used == 3`,
`verify.charged_worker_runs == 1`, and the on-disk run record (`769-794`). The
existing infrastructure-loss and unexpected-exception tests retain full STOP
coverage (`225-253,797-820`).

## Prior findings closure check

| Prior finding | R4 result | Evidence / qualification |
|---|---|---|
| R1 M1 — live incumbent exposed to E1 | **Closed within trust boundary** | E1 sees pinned snapshots; provisional/verify consume a private verified copy (`controller_v2_diff.py:647-716`; `campaign_v2_diff.py:503-518`). Deliberate mutator races remain outside C1. |
| R1 M2 — shallow/mutable E1 forecast | **Closed** | Recursive freeze, private accepted E1 copy/hash, and fresh callback clones (`controller_v2_diff.py:77-113,442-503`; `campaign_v2_diff.py:799-805`). |
| R1 M3 — mutate-then-rebind callback context | **Closed** | Pre/post private and callback digests plus clone isolation (`campaign_v2_diff.py:470-483`); regressions `438-509,657-691`. |
| R1 M4 — mutable/unverified retained candidate | **Closed within trust boundary** | E1 evidence and runner-produced candidate are pinned and compared (`campaign_v2_diff.py:819-834`); keep re-verifies before promotion `884-891`. |
| R1 M5 — sparse verify infrastructure STOP | **Closed** | Full `append_stop` and verify single-writer wrapper (`campaign_v2_diff.py:451-462,586-604`); R4 capture preserves executed evidence/charge. |
| R1 m1/m2 — verify plan/seed binding | **Closed** | Canonical pair/seed/role order and ordered list/tuple declarations (`controller_v2_diff.py:319-379,516-525`). |
| R2-B1 — promoted state not pinned | **Closed within trust boundary** | Runner `code` must match the E1 candidate complete-tree digest; kept promotion becomes the next expected tree (`campaign_v2_diff.py:827-834,884-891`). |
| R2-B2 — escaping symlink referents | **Closed by fail-closed policy** | Escaping symlinks and hardlinked regular files are refused (`controller_v2_diff.py:551-587`); external-data regression stops before baseline (`test_trackg_d3c_c1.py:709-724`). |
| R2-M1 — accepted E1 digest recomputed | **Closed** | Accepted private copy/hash is anchored once (`campaign_v2_diff.py:799-805`) and cloned for later callbacks. |
| R2-M2 — verify STOP only for anticipated exceptions | **Closed** | Outer wrapper catches every ordinary `Exception` once (`campaign_v2_diff.py:586-604`). |
| R2-m1 — direct unordered `VerifyResult` seeds | **Closed** | Ordered list/tuple required (`controller_v2_diff.py:319-326`); regression `863-867`. |
| R3-B1 — E2/keep aliasing and uncanonicalized decisions | **Closed** | Fresh context/decision clones and base-class private serialization; see above. |
| R3-B2 — post-run verification loses executed record/charge | **Closed** | `on_result` capture precedes post-run verification; see above. |

## Additional R4 checks

- **State aliasing.** No callback-retained context or decision object is reused as
  private canonical state. Nested forecast/detail/history/node/application/outcome/
  run/verify JSON is copied in both directions. Ledger records are deep-copied on
  the controller path (`campaign_v2_diff.py:427-431`).
- **Hash/canonicalization.** JSON hashing remains sorted-key, compact, finite-only
  SHA-256 over thawed JSON (`controller_v2_diff.py:111-113`). Complete-tree
  manifests include root/entry kinds, modes, sizes, file hashes, symlink targets,
  new files and uncovered files (`551-591`). The exact diff and tree hashes are
  bound above.
- **Charge accounting.** Baseline, each provisional retry, and each executed verify
  run increment the actual worker charge once in `capture_result`. Verify records
  are kept separate from provisional `runs`; the required `worker_runs=4` decision
  charge is not added a second time to actual accounting. E1 skips run no candidate
  worker.
- **STOP ledger.** Verify has one idempotent STOP writer. Post-run verification
  failures retain the captured record and actual charge. Complete STOP entries are
  deep-copied before append.
- **No-controller regression.** The original strictly-better branch, ledger keys,
  append semantics, runner source, and retry behavior remain on the default path.
  The new counters and controller ledger keys are guarded by `controller is not
  None`.
- **Import closure.** The cumulative delta changes only the two engine files and
  the C1 test file. `noise_floor` and the package initializer do not import the new
  controller module.

## Finding carried forward

### R3-m1 (minor) — `pin_tree` accepts a symlink as the tree root without hashing its contents

`_tree_manifest` calls `root.is_dir()` and then records the root's own `lstat`
entry (`controller_v2_diff.py:551-586`). A symlink root can therefore receive a
digest for the link rather than the referent tree. Campaign-created incumbent,
candidate, baseline, and execution roots are ordinary directories, and replacing
one with a symlink is within the deliberate-mutator limitation. This remains
non-blocking for C1. A public complete-tree helper should reject a symlink root
with `lstat` in a follow-up.

## Explicit trust-boundary limitation (not a C1 blocker)

Per the root's scope ruling, `D3CController` and `D3CKeepRule` are trusted
in-process Paper B adapter code, not adversarial plugins. C1 does not provide OS
sandboxing against a callback or worker deliberately spawning mutators or
rewriting its own run tree. Two residual paths are therefore disclosed but not
used for this verdict:

- `WorkingCopyRunner.prepare` makes a second mutable copy at
  `<runs_root>/<run_id>/work` after `execute_runner` has pinned its private source.
  A deliberate mutator can change an editable/uncovered file after the `code`
  snapshot and restore it before post-checks. This belongs to runner/isolation
  hardening and real-worker smoke.
- The baseline uses the live kit as its runner source, and the post-run
  `base_result.code_dir` pin is not compared with the pre-run kit pin. A deliberate
  unisolated baseline worker can modify its sibling `code` tree before that pin.

The symlink policy is fail-closed: an escaping `data` link is rejected before the
baseline worker. Because the T1 port policy expects `data` to be an external link,
runner-side materialization or an equivalent reviewed policy is required before a
real D.3c smoke.

## Root-attributed test evidence (not rerun by this reviewer)

The coordinator/root reported for the exact tip:

- C1-focused: **59 passed in 5.66 s**.
- Broader focused: **169 passed, 2 skipped, 3 known environment deselections in
  11.55 s**.
- Clean matched base full suite: **92 failed, 858 passed, 39 skipped, 1 deselected,
  3 errors in 46.36 s**.
- Tip full suite: **92 failed, 917 passed, 39 skipped, 1 deselected, 3 errors in
  51.06 s**.
- Exact FAILED/ERROR ID comparison: **95 base / 95 tip; 0 new, 0 missing**.
- The **59 additional tip passes** are the C1 tests. The sole full-suite deselection
  is the documented pre-existing macOS hang.

These results are attributed to root and are not presented as reviewer-run
evidence. The ACCEPTED verdict rests on the code audit above and the matched
failure-ID comparison, not on raw pass counts alone.

## Disposition

**ACCEPTED.** R3-B1 and R3-B2 are closed; no blocking or major finding remains at
`c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e`. R3-m1 is carried as a non-blocking
minor follow-up. This review-only branch is committed and pushed as
`review-20261211-d3c-c1-r4`; no main push or candidate edit is performed.
