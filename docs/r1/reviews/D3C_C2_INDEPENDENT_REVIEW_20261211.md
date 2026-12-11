# Independent tier-E review — Paper B D.3c C2 worker-run and LLM-call caps

**Review date:** 11 December 2026

**Reviewer:** fresh independent tier-E reviewer (did not author the candidate)

**Candidate:** `local-20261211-d3c-c2` @ `6228840445490527768513207b5a4af0ddd88866`

**Unit base:** `c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e` (accepted C1 R4; also the C2 full-suite base)

**Original requested tip:** `f6654a95083274f5b0d54c78d14d378f6651e10d` (merge of C1 R4 and C2)

**Remediation reviewed:** `f6654a95083274f5b0d54c78d14d378f6651e10d..6228840445490527768513207b5a4af0ddd88866`

**Review-only worktree:** `/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-c2-review-20261211`

**Review branch:** `review-20261211-d3c-c2` (created at `f6654a9`, then fast-forwarded to the remediated tip)

## Structured binding

```json
{
  "schema": "r1_d3c_independent_review_binding/v1",
  "verdict": "ACCEPTED",
  "code_commit": "6228840445490527768513207b5a4af0ddd88866",
  "code_sha256": "6d7a17618efe9b16a305d62c658fbbffc2ce2486be5fff091513324d5171aa24",
  "code_sha256_basis": "sha256 of git diff --binary c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e..6228840445490527768513207b5a4af0ddd88866",
  "base_commit": "c9d26a8decd7c7f7e1dfc5502fe20bac338ee48e",
  "base_tree": "611173b0377ba8f83eceb10ec7e3b867b74323ce",
  "code_tree": "f44507d11513ca381fd226d7bc654526dd37aa41",
  "original_base_commit": "cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98",
  "original_base_tree": "45036e7d66ae1b729e1110951830c6523d1ce937",
  "cumulative_code_sha256": "18f8f1ff95a435ff4f5cb5997014a7a000efc057517d44b9199200b7a3bd21cb",
  "cumulative_code_sha256_basis": "sha256 of git diff --binary cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98..6228840445490527768513207b5a4af0ddd88866",
  "reviewed_merge_commit": "f6654a95083274f5b0d54c78d14d378f6651e10d",
  "reviewed_merge_tree": "f3e05d665a1b8e1515382a88cb7c1dce6ec0dd50",
  "c2_branch_tip": "147cff35099719f67d69388b7a5e9a7dd6e4f707",
  "remediation_from": "f6654a95083274f5b0d54c78d14d378f6651e10d",
  "remediation_diff_sha256": "b6bd2c60eee45208bac54d4ebf3960b330e26cbef75efb9304e48f89404fc473",
  "remediation_diff_sha256_basis": "sha256 of git diff --binary f6654a95083274f5b0d54c78d14d378f6651e10d..6228840445490527768513207b5a4af0ddd88866",
  "tracked_tree_listing_sha256": "71e344bb2db4e9690f7ec34a26aaf8630e31334bbac074fb59f232101831aaf1",
  "tracked_tree_listing_basis": "sha256 of git ls-tree -r 6228840445490527768513207b5a4af0ddd88866",
  "file_sha256": {
    "src/autoresearch/trackg/campaign_v2_diff.py": "ca344afddb111c063f79272812a8d0ad6d654f23367935ef8fdddfcedb22b371",
    "src/autoresearch/trackg/controller_v2_diff.py": "dd5bfbd2e1524530e2c9f3ffcfe2c7447eea2059bf3bc2983147489f3025c746",
    "tests/trackg/test_trackg_d3c_c1.py": "54685e0840fa29ad182088dbc4175b022f62b48e110017ccd660779e535cf03c",
    "tests/trackg/test_trackg_d3c_c2.py": "d7f044144ae97c890f56e67160da232e045dba0ae23aafad95097e27b208fcd4"
  },
  "blocking_findings": [],
  "major_findings": [],
  "minor_findings": [],
  "closed_review_findings": ["C2-B1"],
  "pytest_run_by_reviewer": false,
  "reviewer_synthetic_probes": "At f6654a9 only, after root reported that suite complete: isolated append-guard probe; 10- and 80-proposal E1-skip campaigns; 80 invalid-proposal campaigns with default allocator and PYTHONMALLOC=malloc. No probe was run at 6228840 while root's full suite was running.",
  "candidate_edited_by_reviewer": false,
  "root_remediated_tip_test_evidence": {
    "f6654a9_c1_c2_focused": "88 passed in 8.17s",
    "6228840_c1_c2_focused": "89 passed in 8.30s",
    "f6654a9_full_base": "92 failed, 917 passed, 39 skipped, 1 deselected, 3 errors in 51.06s",
    "f6654a9_full_tip": "92 failed, 946 passed, 39 skipped, 1 deselected, 3 errors in 54.91s",
    "f6654a9_full_id_comparison": "95 base / 95 tip FAILED+ERROR IDs; 0 new, 0 missing; +29 passes attributed to C2 tests",
    "6228840_initial_contaminated_full": "91 failed, 948 passed, 39 skipped, 1 deselected, 3 errors; 94 IDs; 0 new, 1 missing baseline artifact-report failure caused by an untracked generated report; not used for acceptance",
    "6228840_clean_full_base": "92 failed, 917 passed, 39 skipped, 1 deselected, 3 errors in 51.06s",
    "6228840_clean_full_tip": "92 failed, 947 passed, 39 skipped, 1 deselected, 3 errors in 54.65s",
    "6228840_clean_full_id_comparison": "95 base / 95 tip FAILED+ERROR IDs; 0 new, 0 missing; +30 passes attributed to C2 tests",
    "6228840_clean_full_log": "/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-evidence-20261211/c2-clean-full-suite.log",
    "6228840_clean_full_log_sha256": "349bf84cfc35e07b7d83feeeda0756cb526003986fed2bcf6d1e0fa614c622af",
    "6228840_clean_comparison": "/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-evidence-20261211/c2-clean-failure-comparison.json",
    "6228840_clean_comparison_sha256": "9665f67236a6d9951bcb3163b8ef60e04b04549ebfcaad94f61f1dfdf61c5442"
  },
  "trust_boundary_limitations": [
    "C1 R4's trusted-in-process controller/keep-rule boundary is unchanged; C2 is not an OS sandbox against deliberately spawned mutators or worker self-tampering.",
    "C1 R4's carried R3-m1 root-symlink limitation is unchanged and remains outside the campaign-created ordinary-directory path.",
    "Normal capped completion writes the summary; abnormal STOP paths such as baseline_failed, transport, integrity, controller-contract, and over-cap refusals retain their STOP ledger record and do not masquerade as normal capped completion."
  ],
  "push_performed": true,
  "push_target": "review-20261211-d3c-c2",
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
and PLAN row `R1-D3C-SCOPE-Q1-Q8` in `docs/r1/PLAN.md` on that main ref
(full-file SHA-256
`bbba8e873b6d92c3e00f78d28dd274eadfc41abf84494fb6168594cfce4cd674`;
author row commit `969c9ba03ba8820788db12d077dc2f9ddbaac7c0`). The author selected
Q1(a), Q2(b), Q3=12, Q4(a) (20 worker runs plus an 80-call cap), Q5(a), Q6(a)/(d),
Q7(a), and Q8=150 GPU-h. C2 is the worker-run/LLM-call budget unit and must leave
base files and `noise_floor`'s import closure unchanged.

Read the complete C1 R4 independent review at
`b3eba6d873e3158f593a4cfe8ceab0c54f4755be` (review-file SHA-256
`7ba79bd45cf59b719a893f9cd81737994acc7272fcc487bcad6e3d128e365ada`).
Read the complete original C2 delta and merge resolution
`c9d26a8..f6654a9` (three paths, 479 insertions and 22 deletions), the complete
remediation `f6654a9..6228840` (two paths, 12 insertions and 4 deletions), the
final C2 delta `c9d26a8..6228840` (three paths, 487 insertions and 22 deletions),
and the complete cumulative `cbf7a003..6228840` delta (four paths, 2,477 insertions
and 23 deletions). The full tip versions of the changed source and test files were
read. The C1 test file is byte-identical to C1 R4; the controller module differs
from C1 R4 only in the C2 budget documentation and paired-cap validation.

No candidate file was edited. No pytest suite was run by this reviewer; the
standalone synthetic probes are disclosed below. No credentials, labels, real
evaluation data, or servers were accessed. The review worktree is clean.
Cumulative and remediation `git diff --check` runs are clean.

## Requirement check

| C2 requirement | Result | Evidence / qualification |
|---|---|---|
| W worker runs plus LLM-call cap; D.3c values 20/80 | **Pass** | Constants `campaign_v2_diff.py:109-114`; paired configuration and positive-integer checks `410-416`; tests `test_trackg_d3c_c2.py:78-80,257-280`. |
| Baseline, provisional, infrastructure retries, and all four verify runs charged | **Pass** | Baseline/provisional/retry capture `campaign_v2_diff.py:611-679`; verify capture `738-749`; accounting test `83-109`. The required decision charge is not added again. |
| Skips, invalid proposals, inert/duplicate not-run diffs cost no worker run | **Pass** | Worker charge only when `executed` is true `630-633,745-748`; E1 skip `915-916`; invalid proposal `859-861`; tests `125-145,293-305`. Their manager calls remain charged. |
| Manager and controller/keep calls charged | **Pass** | Manager charge before the call `847-850`; common callback charge `548-578`; tests `125-172`. Invalid proposals and E1 skips are included. |
| `ended_on` exactly `worker_runs`, `llm_call_cap`, or `no_fundable_candidate` | **Pass** | `ENDED_ON` `112`; termination ordering `488-500`; summary `513-519`; tests `175-224`. |
| Cap precedence: worker, then LLM, then unfundable verify | **Pass** | `termination_reason` checks worker equality before LLM equality and only then `unfundable` `491-500`; verify branch `968-970`; tests `193-224`. |
| In-flight step completes at an exactly reached cap; over-cap refuses | **Pass** | Callback check refuses only `>` `575-577`; step-level termination occurs after append `1012-1014`; tests `147-172,204-224`. A new manager call is not started after a cap is reached. |
| Verify with 1-3 worker runs remaining ends `no_fundable_candidate` | **Pass** | Affordability check `968-970`; tests `175-190`. Zero remaining ends `worker_runs`; a simultaneously reached LLM cap takes precedence over unfundable. |
| Retry suppression at the worker cap | **Pass** | Top-of-loop cap check `620-624`; test `111-123`. No extra worker is invoked after the cap is reached. |
| Proposal cap nonbinding in capped mode | **Pass** | Configuration requires `budget >= llm_call_cap` `415-416`, so the loop cannot exhaust the proposal cap before the LLM cap; summary reports both `518-523`; tests `257-280`. |
| Write-once summary plus one distinct ledger line, capped only | **Pass** | `finish` `502-527`; summary file uses exclusive create `521`; one new `campaign_summary` entry `525-526`; tests `239-254,320-347`. The uncapped path never calls `finish`. |
| Partial, malformed, and over-cap states refuse | **Pass** | Paired/type/range checks `410-416`; over-cap checks `491-493,575-577,620-622,632-633,748-749,849-850`; tests `162-172,257-290`. |
| Uncapped path unchanged | **Pass** | Final `append` is byte-for-byte the C1 R4 implementation `454-459`; no summary path is written; original no-controller append remains `644-645`; tests `320-347`. |
| No double charge from `on_result` | **Pass** | `on_result` is installed when controller or capped `637`; the legacy post-return append runs only when neither `644-645`; verify has a separate capture `738-749`. Tests `83-109` and the C1 R4 post-run-failure regressions pass at the merged tip. |
| C1 R4 integrity not weakened | **Pass** | C1 R4 test file identical; controller delta is only C2 budget facts/pair validation; C1 callback cloning, snapshot pinning, verify binding, and early result capture remain; 89 focused C1+C2 tests pass at `6228840`. |

## Closed review finding

### C2-B1 (blocking at `f6654a9`, closed at `6228840`) — recyclable `id(entry)` deduplication in the append-only ledger

The original merge added `appended_ids: set[int]` and made `append` return without
writing whenever `id(entry)` had been seen. Controller-path append stores a
deepcopy, not the original entry, and per-step entry dictionaries are transient.
Object IDs are reusable after destruction, so this was allocator-dependent silent
ledger suppression and also changed the accepted uncapped controller path.

Evidence collected at `f6654a9`:

- An isolated probe of the exact guard/deepcopy loop over 100 transient dictionaries
  appended only 2 entries and reported 98 ID collisions.
- Actual synthetic campaigns with 10 and 80 E1-skip proposals, 80 invalid proposals,
  and 80 invalid proposals under `PYTHONMALLOC=malloc` did not trigger suppression in
  that allocation pattern; all retained every step and one summary. This did not
  make the recyclable-ID contract sound for an append-only audit ledger.

Root removed the guard entirely. At `6228840`, `append` is again the C1 R4
implementation, and `test_many_transient_controller_entries_are_all_retained`
(`tests/trackg/test_trackg_d3c_c2.py:308-317`) requires ten transient skipped steps
to appear in both returned entries and the on-disk ledger. The finding is closed;
no blocking or major finding remains open.

## Additional accounting and merge checks

- **Single charge site.** Baseline/provisional/retry runs increment
  `worker_runs_used` only in `capture_result`; verify runs increment it only in the
  verify capture. `D3CDecision.worker_runs` is a contract/affordability fact, not a
  second accounting increment.
- **Summary consistency.** Summary counters come from the same harness-owned
  counters used for enforcement. The distinct ledger line embeds the same summary
  dictionary; controller-path append deep-copies it. Exclusive file creation makes
  a second summary write fail rather than overwrite.
- **Malformed controller accounting.** `D3CBudget` rejects inconsistent remaining
  values, usage above either cap, and partial cap pairs
  (`controller_v2_diff.py:145-178`). Campaign-level cap checks fail closed before
  another worker or manager call.
- **Merge resolution.** The merge retained C1 R4's early `on_result` capture and
  removed the conflicting post-return append. The final remediation restores the
  accepted C1 R4 append semantics. No base, `noise_floor`, package-initializer, or
  import-closure file is in the cumulative delta.
- **Abnormal STOPs.** Over-cap, integrity, transport, controller-contract, verify,
  and baseline-failure paths are not normal capped completion and do not emit a
  misleading success summary. Their STOP evidence remains in the ledger.

## Reviewer synthetic probes (not pytest)

After root reported the `f6654a9` full suite complete, and before root started the
`6228840` full suite, this reviewer ran standalone synthetic probes using the
candidate's real campaign/runner and the repository's fake node fixture. No real
labels or evaluation data were used. The probes covered the transient-entry issue
above; the 10/80-skip and 80-invalid campaigns all produced complete ledgers and
matching summary counts. No runtime probe was run at `6228840` while root's suite
was active; root's new 10-proposal regression and focused result cover the
remediation.

## Root-attributed test evidence (not rerun by this reviewer)

Root reported:

- `f6654a9` C1+C2 focused: **88 passed in 8.17 s**.
- `f6654a9` full suite at C2 base `c9d26a8`: **92 failed, 917 passed, 39 skipped,
  1 deselected, 3 errors in 51.06 s**.
- `f6654a9` full suite: **92 failed, 946 passed, 39 skipped, 1 deselected, 3 errors
  in 54.91 s**.
- Exact `f6654a9` comparison: **95 base / 95 tip FAILED+ERROR IDs; 0 new, 0
  missing**. The 29 additional passes are C2 tests.
- Remediated `6228840` C1+C2 focused: **89 passed in 8.30 s**.
- The first `6228840` full-suite attempt was contaminated by an untracked generated
  artifact report in the scratch checkout: **91 failed, 948 passed, 39 skipped,
  1 deselected, 3 errors; 94 IDs; 0 new, 1 missing**. Root removed the generated
  file and reran clean. That contaminated result is not used for acceptance.
- Clean `6228840` matched comparison: base **92 failed, 917 passed, 39 skipped,
  1 deselected, 3 errors in 51.06 s**; tip **92 failed, 947 passed, 39 skipped,
  1 deselected, 3 errors in 54.65 s**; **95 base / 95 tip FAILED+ERROR IDs; 0 new,
  0 missing**. The 30 additional passes are C2 tests.
- The reviewer verified the clean log SHA-256
  `349bf84cfc35e07b7d83feeeda0756cb526003986fed2bcf6d1e0fa614c622af` and read the
  comparison JSON (SHA-256
  `9665f67236a6d9951bcb3163b8ef60e04b04549ebfcaad94f61f1dfdf61c5442`), which
  records 95 IDs on each side and empty `new_ids`/`missing_ids`.

The ACCEPTED verdict rests on the code audit and the clean matched-ID comparison,
not raw pass counts alone.

## Disposition

**ACCEPTED.** C2-B1 is closed and no blocking or major finding remains open at
`6228840445490527768513207b5a4af0ddd88866`. The C1 R4 callback isolation and early
charge capture remain intact, the C2 cap/accounting requirements pass, and the
clean full suite has zero new or missing FAILED/ERROR IDs. This review-only branch
is committed and pushed as `review-20261211-d3c-c2`; no main push or candidate edit
is performed.
