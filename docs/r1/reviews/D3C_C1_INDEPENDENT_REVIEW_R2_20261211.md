# Independent tier-E review R2 — Paper B D.3c C1 controller hooks

**Review date:** 11 December 2026

**Reviewer:** fresh independent tier-E reviewer (did not author the candidate)

**Candidate:** `local-20261211-d3c-c1` @ `fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e`

**Original base:** `cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98` (verified direct ancestor and merge base)

**Remediation delta reviewed:** `562a1a48d17ddb2a287e9f9bd5a8d5fcadd79c37..fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e`

**Prior review:** `origin/review-20261211-d3c-c1` @ `95581bca6ae526494ebe5e15242645d0e5d921d1`

**Review-only worktree:** `/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-c1-review-r2-20261211`

**Review branch:** `review-20261211-d3c-c1-r2` (created at the exact candidate tip)

## Structured binding

```json
{
  "schema": "r1_d3c_independent_review_binding/v1",
  "verdict": "NOT ACCEPTED",
  "code_commit": "fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e",
  "code_sha256": "d0e66d93c15d8f22be7a6a3a6a837ab72bc0b12ad5ba2e09ea7f29e939665033",
  "code_sha256_basis": "sha256 of git diff --binary cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98..fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e",
  "base_commit": "cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98",
  "base_tree": "45036e7d66ae1b729e1110951830c6523d1ce937",
  "code_tree": "e8e175da5b846eb85637b73b086aa102ee4c2f13",
  "tracked_tree_listing_sha256": "b800a87223131af7412f9264a523ed31688fc45cb202d03a26aaf335779d2458",
  "tracked_tree_listing_basis": "sha256 of git ls-tree -r fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e",
  "remediation_from": "562a1a48d17ddb2a287e9f9bd5a8d5fcadd79c37",
  "remediation_diff_sha256": "698208d2f45ba05a5762eaf56b7626503a8f93e2c0b09c729068279f17b3545c",
  "remediation_diff_sha256_basis": "sha256 of git diff --binary 562a1a48d17ddb2a287e9f9bd5a8d5fcadd79c37..fd6a37fda77e80e2d8aa6f5287f3afacbdf6a90e",
  "prior_review_commit": "95581bca6ae526494ebe5e15242645d0e5d921d1",
  "prior_review_file_sha256": "a6cbd16f0050f566a1dbd795990605674feb3f375e63f0449fdeba43f85ab8ae",
  "file_sha256": {
    "src/autoresearch/trackg/controller_v2_diff.py": "2e8cc64ba4e922104002b5a473b985935ebd1b2e473aa5576b9a0834f0c10e20",
    "src/autoresearch/trackg/campaign_v2_diff.py": "11413f4753647ad7372121a417646a3b81da17b2a91f2475a999a10d7881f4d7",
    "tests/trackg/test_trackg_d3c_c1.py": "b4e8d6ce0cb26bfdd9e763a530d3e1c7fa88bb453d1f5e929990691375adbdda"
  },
  "blocking_findings": ["R2-B1", "R2-B2"],
  "major_findings": ["R2-M1", "R2-M2"],
  "minor_findings": ["R2-m1"],
  "tests_run_by_reviewer": false,
  "root_remediated_tip_test_evidence": "pending",
  "accepted_push_performed": false
}
```

## Authority and scope

Read the coordinator card from Paper B `origin/coord/coordinator` @
`60de0069ddde367605ae5f7b499896c111edf721`
(`tasks/local/20261210-05-d3c-units.md`, SHA-256
`83820fa5de60e09d08244d38fa28b0dec4759bf723b47068f06d23bcb4babeae`),
the D.3c scoping memo from Paper B `origin/main` @
`cddfdf26dfc74c91da8fa438725ad7bc27c1af3c`
(`docs/r1/proposals/D3C_SCOPING_MEMO_20261127.md`, SHA-256
`5eede043f5a563f8897d1eecf2b227d1e87ea072be884177e48ac93fbc0de362`),
and PLAN row `R1-D3C-SCOPE-Q1-Q8` in `docs/r1/PLAN.md` on that main ref
(full-file SHA-256 `bbba8e873b6d92c3e00f78d28dd274eadfc41abf84494fb6168594cfce4cd674`).
The author selected Q1(a), Q2(b), Q3=12, Q4(a), Q5(a), Q6(a)/(d), Q7(a), and
Q8=150 GPU-h. C1 is the engine-file hook and must leave base files and
`noise_floor`'s import closure unchanged.

Read the complete R1 NOT ACCEPTED review and verified its file hash above. Read
the complete cumulative base-to-tip delta (three paths, 1,434 insertions and 18
deletions) and the complete remediation delta (the same three paths, 531
insertions and 101 deletions). I also read the surrounding `runner`,
`diff_support`, `isolation`, `noise_floor`, `manager_v2_diff`,
`proposal_v2_diff`, package initializer, existing v2-diff campaign tests, and
synthetic node fixture.

No candidate file was edited. I did not run pytest or any test suite, import the
candidate for a runtime probe, read credentials/labels/evaluation data, or
contact any server. `git diff --check` was run and is clean. The candidate
commit message reports `py_compile` and `git diff --check`; the `py_compile`
claim is author-attributed and was not rerun.

## Summary

The remediation substantially improves the exposed contract: JSON is
recursively frozen, callbacks have pre/post context digests, the E1 incumbent
and evidence candidate have complete-tree digests, runners receive the pinned
E1 incumbent snapshot rather than the live incumbent, verify STOP entries now
retain the decision chain for outcome-classified infrastructure loss, and
`VerifyResult` has much stronger plan/record binding.

It is nevertheless **not accepted**. The state actually promoted on keep is a
different, unpinned runner directory; escaping symlink referents remain live,
unhashed run inputs; the accepted E1 decision digest is recomputed rather than
anchored; and verify STOP handling still misses unclassified exceptions. The
first two are deterministic callback-to-run-input bypasses of the M1/M4
integrity goal, not merely theoretical races.

## M1–M5 closure check

| R1 finding | R2 result | Evidence / qualification |
|---|---|---|
| M1 — live incumbent exposed to E1 | **Fail** | E1 now receives a separate incumbent snapshot, but the promoted `run/code` state is not pinned (R2-B1), and escaping symlink referents remain mutable live inputs (R2-B2). |
| M2 — shallow/mutable E1 forecast | **Partial / major** | Nested forecast JSON is frozen and a payload digest exists. The digest passed to E2 is recomputed from the retained decision after the worker, not fixed at the accepted E1 boundary (R2-M1). |
| M3 — mutate-then-rebind callback context | **Pass for exposed context** | `ask_controller` records a pre-call digest, verifies snapshots, rejects a changed post-call context, and checks the returned `input_hash` (`campaign_v2_diff.py:451-474`). Regression tests cover E1, E2, verify records, and keep. This does not close the separate filesystem/promotion bypasses. |
| M4 — mutable/unverified retained candidate | **Fail for the promoted candidate** | The E1 evidence snapshot is verified, but the runner's `run/code` snapshot that becomes incumbent is not (R2-B1). |
| M5 — sparse verify infrastructure STOP | **Partial / major** | Outcome-classified verify infrastructure loss now appends the full step, forecast, E2 decision, actual charge, and run evidence (`campaign_v2_diff.py:553-557,594-596`; test `220-248`). Unclassified runner/filesystem exceptions can still escape without a STOP line (R2-M2). |
| R1 m1 — `VerifyResult` plan/actual binding | **Pass** | Canonical run IDs, pair/seed/role order, charged/executed flags, record seeds, outcome kinds, and values are checked (`controller_v2_diff.py:315-367`). |
| R1 m2 — unordered verify-seed declarations | **Partial / minor** | Campaign declarations now require an ordered list/tuple (`controller_v2_diff.py:440-449`), but direct `VerifyResult` construction still normalizes arbitrary iterables (R2-m1). |

The primary C1 control-flow shape remains present: E1 follows parse/apply-check
and precedes the candidate worker; an E1 skip costs the manager call and runs no
candidate worker; E2 can request two candidate/incumbent pairs on two declared
seeds; a completed verify performs four charged runs without retry; the keep
rule replaces the legacy strictly-better comparison; and the no-controller
branch retains its old ledger shape.

## Findings

### R2-B1 (blocking) — The state promoted on keep is not the pinned candidate snapshot

**Where.**

- `PreparedE1.verify()` verifies only the live old incumbent, the E1 incumbent
  snapshot, and the E1 evidence candidate (`controller_v2_diff.py:530-542`).
- The E1 evidence candidate is `<runs>/sNNN_e1/candidate`
  (`controller_v2_diff.py:569-590,602-610`).
- The provisional runner independently creates and returns
  `<runs>/sNNN/code` (`runner.py:280-283,332`).
- The campaign runs the proposal at `campaign_v2_diff.py:694-695`, calls E2 at
  `712-715`, calls keep at `741-742`, and promotes `result.code_dir` at `744-746`.
- The next E1 preflight checks the frozen pin and editable raw state
  (`controller_v2_diff.py:576-580`), then declares success when the live tree
  equals its copy (`585-592`). It has no expected full-tree digest from the
  prior candidate.

**Concrete path.**

1. E1 exposes `context.candidate_path`, so the controller can derive the run
   root and the provisional code path as
   `context.candidate_path.parent.parent / f"s{context.step:03d}" / "code"`.
2. The proposal executes and the runner creates that `code` directory before
   running.
3. During E2 or keep, the controller modifies an uncovered file there (for
   example `config.yaml`, which the synthetic fixture deliberately leaves
   outside both scopes at `tests/trackg/fixtures.py:65-66,93`) or adds a new
   uncovered file.
4. `PreparedE1.verify()` does not visit `run/code`; the E1/E2 context hashes do
   not include it; and the run record's code-state hashes cover editable files
   only (`diff_support.py:315-336`). The callback therefore passes every check.
5. Keep promotes this modified `run/code`. On the next step, the frozen pin and
   editable raw state still match, and the new preflight pins the already
   modified tree as if it were the accepted candidate.

**Impact.** A controller or keep-rule helper can put out-of-diff bytes into the
next incumbent and therefore into later provisional and verify runs without a
contract STOP. The ledger's `e1_candidate_tree_sha256` describes the untouched
E1 evidence snapshot, not the state actually promoted. This directly leaves R1
M1/M4 open.

**Required fix.** Bind the runner-produced candidate code directory to the
pinned E1 candidate with a complete manifest, verify it after the run and
immediately before promotion, and verify every promoted incumbent (including
the baseline) before a manager/controller can observe it. Alternatively,
promote a harness-owned copy of the pinned candidate snapshot rather than a
runner-created path. Add regressions in which E2 and keep each modify an
uncovered file and add a new file in `sNNN/code`; require a STOP before keep or
before any next worker, and assert that the STOP ledger retains both candidate
digests.

The existing snapshot-tamper tests mutate only `sNNN_e1/incumbent` or
`sNNN_e1/candidate` (`tests/trackg/test_trackg_d3c_c1.py:391-430`), so they do not
exercise the promoted path.

### R2-B2 (blocking) — Escaping symlink referents are outside the manifests and remain live run inputs

**Where.**

- `_tree_manifest` records a symlink's target text and mode but does not visit
  or hash its referent (`controller_v2_diff.py:482-490`).
- All three E1 copies preserve symlinks (`controller_v2_diff.py:575,581,584`),
  as does the runner's working-copy copy (`runner.py:202`).
- The frozen-file pin also records a symlink by target only
  (`isolation.py:207-216`).
- The normal node shape explicitly permits `data` to be an external symlink
  (`tests/trackg/port_support.py:150-151`), and the runner resolves that link
  when constructing the worker sandbox (`runner.py:436-438`).

**Concrete path.** For a node with `data -> /writable/path/data`, an E1 callback
writes through `context.incumbent_path/data/...` (or the candidate snapshot's
link). The symlink target string and mode do not change, so the live,
incumbent, candidate, and frozen hashes all remain unchanged. The runner then
preserves the same link and training reads the modified external referent.
The same input reaches candidate and incumbent verify runs. No STOP occurs.

**Impact.** The advertised private complete-tree snapshot is not a closure of
the run inputs. A controller can alter data/code outside the declared diff and
outside every pinned manifest. This is deterministic whenever the escaping
referent is writable by the harness user; the code does not enforce read-only
or otherwise disposition that condition.

The related verify-to-copy sequence is also point-in-time rather than
immutable: `PreparedE1.verify()` is followed by `runner_factory(...).run(...)`
(`campaign_v2_diff.py:566-572,690-695`). A callback-created concurrent mutator
can act after the check and before/during `copytree`. For an escaping symlink,
it can continue changing the referent while the worker reads it. Another
post-callback hash alone would not close that race.

**Required fix.** Adopt an explicit symlink policy. Materialize run-relevant
escaping referents into private snapshots, or bind their complete referent
manifests and enforce immutability/read-only access for the whole campaign;
reject unsupported escaping links before E1. Verify the runner's copied work
tree against the bound input before execution, not only the source path before
copying. Add a writable external-data symlink test in which E1 mutates the
referent and require a STOP before any candidate worker.

**Hardlink residual.** The manifest records no inode/link-count identity, and
`copytree` materializes independent regular files rather than preserving
internal hardlink groups. Replacing an existing snapshot file with a hardlink
to an identical external regular file therefore leaves its manifest unchanged.
This is not needed for the deterministic symlink exploit above, but hardlinks
should be rejected or explicitly represented if inode aliasing is in scope.

### R2-M1 (major) — The accepted E1 decision digest is recomputed, not anchored

**Where.**

- `D3CDecision` is frozen and has a complete payload digest
  (`controller_v2_diff.py:178-214`).
- The campaign stores the accepted E1 record at
  `campaign_v2_diff.py:684-686`.
- Both E2 constructions pass `e1_decision.payload_hash()` computed at that
  later time (`campaign_v2_diff.py:705-709,724-728`).
- `E2Context` checks only that this supplied digest matches the decision object
  as it exists at construction (`controller_v2_diff.py:390-398`).

**Concrete path.** A controller retains its E1 `D3CDecision`. During the
provisional worker, a callback-created concurrent task uses
`object.__setattr__(decision, "forecast", replacement)` (the same mutation
primitive already used by the candidate's mutate-then-rebind tests at
`tests/trackg/test_trackg_d3c_c1.py:440,456,475,499`). E2 then recomputes the
payload hash from the changed object and accepts it. The ledger's E1 forecast
and `payload_hash` remain the originals because `to_dict()` was copied at the
E1 boundary, while E2 and keep see the replacement.

**Impact.** R1 M2 is only partially closed. The exact E1 forecast is not bound
to the accepted E1 payload across the worker, and the in-memory decision chain
can diverge from the ledger. If `object.__setattr__` on frozen dataclasses is
intentionally outside the trust boundary, that exception needs to be explicit;
it is inconsistent with the candidate's own context-mutation tests.

**Required fix.** Compute and retain the E1 payload digest once immediately
after E1 validation, and pass that same private constant to every E2 context.
Keep a private canonical decision copy if the retained object remains
reachable. Add a regression that replaces the retained decision's forecast
during the worker and requires either a STOP or the original digest/forecast
at E2 and keep.

### R2-M2 (major) — Verify STOP ledger is complete only for anticipated exception types

**Where.** `run_verify` catches `D3CContractError` and `IntegrityError` around
snapshot verification/runner execution (`campaign_v2_diff.py:565-578`), handles
record-gate refusal (`586-591`), and handles outcome-classified infrastructure
failure (`594-596`). `_tree_manifest` performs raw `lstat`, `listdir`, and file
opens (`controller_v2_diff.py:483-497`), while `TreeSnapshot.verify` does not
wrap `OSError` (`524-527`).

**Concrete path.** A nested snapshot file deleted before a verify run raises
`FileNotFoundError`, not `D3CContractError`. A runner/copy/sandbox `RunnerError`
or other ordinary `OSError` similarly escapes the `run_verify` `try` without
`append_stop`. The campaign aborts with the prior ledger line only, losing the
E1 forecast, E2 verify request, actual charge, and partial verify scene.

**Impact.** The specific infrastructure-outcome case from R1 M5 is fixed, but
“complete verify STOP ledger” is not true for all verify aborts. Snapshot
tampering and host/copy failures are exactly the cases where the complete
decision chain must remain available.

**Required fix.** Normalize manifest/filesystem failures to
`D3CContractError` and ensure every non-`BaseException` verify abort appends the
complete step exactly once before propagating. Add tests for a runner-raised
`RunnerError`/`OSError` and for nested snapshot deletion, asserting the full
STOP keys and actual accounting.

### R2-m1 (minor) — Direct `VerifyResult` construction still accepts unordered seed iterables

`validate_verify_seeds` now requires list/tuple, but `VerifyResult` still calls
`tuple(...)` on `self.seeds` after only checking its length
(`controller_v2_diff.py:315-320`). A direct construction with a set whose
iteration yields increasing values can pass. The campaign-generated path is
safe, so this is nonblocking, but R1 m2 is not fully closed at the contract
layer. Require an ordered list/tuple in `VerifyResult` too and add direct
set/dict/generator rejection tests.

## Checks that passed by inspection

- **Exact target and hygiene.** The candidate tip is the direct child of the
  requested base; merge base is the base; both cumulative and remediation
  `git diff --check` runs are clean; the review worktree began at the exact tip.
- **Recursive JSON and callback binding.** Exposed mappings are copied into
  `MappingProxyType`/tuples, non-finite floats and non-JSON values are refused,
  canonical hashes sort keys, and pre/post callback digests reject the tested
  mutate-then-rebind patterns (`controller_v2_diff.py:73-109,234-256,401-405`;
  `campaign_v2_diff.py:451-474`).
- **Pinned source for ordinary runs.** The provisional and verify runner calls
  use `prepared.incumbent_snapshot.path`, not the live incumbent
  (`campaign_v2_diff.py:690-695,720-722`). R2-B1 concerns the separate state
  promoted after the run, not this source argument.
- **Completed verify and accounting.** Two strictly increasing declared seeds
  produce candidate/incumbent pairs in order; all four runs are charged; the
  verify path does not enter the infrastructure rerun loop; the first
  outcome-classified infrastructure loss STOPs and records the actual charge
  (`campaign_v2_diff.py:532-612`). Baseline, provisional retries, and verify
  executions increment `worker_runs_used`; manager calls are charged before
  `propose`, including invalid proposals and E1 skips.
- **No-controller behavior.** The original branch remains at
  `campaign_v2_diff.py:650-666`; new ledger keys and counters are guarded by
  `controller is not None`; `append` deep-copies only on the controller path;
  and the default `source_dir=None` preserves the old runner source.
- **`noise_floor` import closure.** Static imports do not connect
  `noise_floor` to `campaign_v2_diff` or `controller_v2_diff`; the new controller
  module is outside that closure. The candidate's subprocess assertion was not
  run by this reviewer.

## Root-attributed test evidence — pending

At review start, the task states that root has **not** run tests on the
remediated tip and that a matched base full suite is still running. No
remediated-tip focused-suite or full-suite result has been supplied. Therefore:

- remediated-tip focused result: **pending root**;
- remediated-tip full-suite result: **pending root**;
- matched-base full-suite result: **pending root**;
- candidate tests, including the new tamper/STOP regressions: **not run by this
  reviewer**.

The NOT ACCEPTED verdict rests on the code paths above and does not depend on
a test-count difference. Root test results cannot by themselves close R2-B1 or
R2-B2 without code changes and regressions that exercise those paths.

## Disposition

**NOT ACCEPTED.** Remediate R2-B1, R2-B2, R2-M1, and R2-M2, and fix or explicitly
disposition R2-m1 and the hardlink residual. Submit a new exact tip for
independent re-review. No accepted binding is published and no accepted push is
performed.
