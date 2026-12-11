# Independent tier-E review — Paper B D.3c C1 controller hooks

**Review date:** 11 December 2026  
**Reviewer:** fresh independent tier-E reviewer (did not author the candidate)  
**Candidate:** `local-20261211-d3c-c1` @ `562a1a48d17ddb2a287e9f9bd5a8d5fcadd79c37`  
**Base:** `cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98` (verified direct parent and merge base)  
**Review-only worktree:** `/Users/wongdowling/Documents/agent_paper_B-workers/local/.scratch/d3c-c1-review-20261211`  
**Review branch:** `review-20261211-d3c-c1` (created at the exact candidate tip)

## Structured binding

```json
{
  "schema": "r1_d3c_independent_review_binding/v1",
  "verdict": "NOT ACCEPTED",
  "code_commit": "562a1a48d17ddb2a287e9f9bd5a8d5fcadd79c37",
  "code_sha256": "08747934ecaeadaf5491a6ccf929f44a094e61ba9f977754aba8584ed693fbe9",
  "code_sha256_basis": "sha256 of git diff --binary cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98..562a1a48d17ddb2a287e9f9bd5a8d5fcadd79c37",
  "base_commit": "cbf7a0030d73fbc73e2735a6b0e33f25ddf04a98",
  "file_sha256": {
    "src/autoresearch/trackg/controller_v2_diff.py": "b919e1293b894a5547d3cbed7f22666c8e8389de0daa45a706ba7452a9e61c0e",
    "src/autoresearch/trackg/campaign_v2_diff.py": "1e4f01cc6810cf98e639ee5f6aa13d0e5f7202a7b26a959532b2ef0f1d818baa",
    "tests/trackg/test_trackg_d3c_c1.py": "4f55f0df33e5aa9d5f2ac5a134c70b831186ad32f704573dfa22b7d4cead585c"
  },
  "blocking_findings": ["M1", "M2", "M3"],
  "major_findings": ["M4", "M5"],
  "minor_findings": ["m1", "m2"],
  "tests_run_by_reviewer": false,
  "push_performed": false
}
```

## Authority and scope

Read the coordinator card from Paper B `origin/coord/coordinator` @
`60de0069ddde367605ae5f7b499896c111edf721`
(`tasks/local/20261210-05-d3c-units.md`, SHA-256
`83820fa5de60e09d08244d38fa28b0dec4759bf723b47068f06d23bcb4babeae`),
the D.3c scoping memo §2 from Paper B `origin/main` @
`cddfdf26dfc74c91da8fa438725ad7bc27c1af3c`
(`docs/r1/proposals/D3C_SCOPING_MEMO_20261127.md`, SHA-256
`5eede043f5a563f8897d1eecf2b227d1e87ea072be884177e48ac93fbc0de362`),
and PLAN row `R1-D3C-SCOPE-Q1-Q8` in `docs/r1/PLAN.md` on that same main ref.
The author selected Q1(a), Q2(b), Q3=12, Q4(a), Q5(a), Q6(a)/(d), Q7(a), Q8=150 GPU-h;
C1 is the engine-file controller hook and must leave base files and
`noise_floor`'s import closure unchanged.

Reviewed the complete base-to-tip diff: three paths, 1,000 insertions and
14 deletions. I also read the surrounding `diff_support`, `runner`, `manager_v2_diff`,
`outcome`, `selection`, `node_template`, `isolation`, `noise_floor`, package initializer,
existing v2-diff campaign tests, and the synthetic node fixture. No candidate file was
edited. I did not run pytest or any test suite, in accordance with the instruction not
to run tests concurrently with the coordinator's matched base suite. I did not read
credentials, labels, evaluation data, or contact any server.

## Summary

The main control-flow shape is present: E1 follows parse/apply-check and precedes the
candidate worker; an E1 skip consumes the manager step and runs no candidate worker;
E2 can request two candidate/incumbent pairs at two declared seeds; a completed verify
performs four charged runs without retry; the injected keep rule replaces the legacy
strictly-better comparison; and the no-controller branch retains the old ledger shape.
The preflight apply-check does not register an evaluated state, so the normal runner's
second apply-check is not poisoned by the first.

The candidate is **not accepted** because the new interface does not preserve the
integrity of the state it exposes. In particular, E1 receives the live incumbent
directory, mutable nested contract objects, and a mutable retained candidate snapshot.
The context hash is checked only after the controller returns. These are not theoretical
concerns about malicious in-process code: an ordinary controller helper that writes a
cache/config file, or a controller that updates a forecast/outcome mapping in place,
can change run inputs or the evidence seen by E2/keep without a contract STOP. The
required verify-infrastructure STOP also drops the controller/proposal context from
the ledger.

## Requirement check

| C1 requirement | Result | Evidence / qualification |
|---|---|---|
| E1 after parse and apply-check, before execution | **Pass** | `campaign_v2_diff.py:648-663`; order test at `test_trackg_d3c_c1.py:114-158`. Parse-invalid proposals still stop before E1, as intended. |
| Execute/skip; skip costs manager call and no candidate worker | **Pass** | Manager charge at `campaign_v2_diff.py:608-611`; skip branch `660-662`; test `161-177`. Baseline remains a charged worker run. |
| E2 keep via injected keep rule with the same E1 forecast | **Fail** | The property path exists (`controller_v2_diff.py:320-335`; campaign `702-711`), but the forecast and surrounding context are mutable and not decision-bound; M2/M3. |
| KG verify r=2 candidate/incumbent pairs on declared seeds | **Pass for completed verify** | Seed validation `controller_v2_diff.py:348-361`; pair plan/execution `campaign_v2_diff.py:518-549`; test `180-215`. Minor validation gaps m1/m2 do not affect the campaign-generated path. |
| Exactly four charged worker runs; no verify retry; infrastructure STOP | **Pass for accounting, fail for STOP audit completeness** | Completed verify charges four (`campaign_v2_diff.py:555-561,588-590`); verify bypasses `run_with_retries`; infrastructure loss STOPs at the first failed run (`571-575`). The STOP line omits the control/proposal record; M5. |
| No-controller behavior and ledger shape unchanged | **Pass by inspection** | The original branch is retained at `campaign_v2_diff.py:629-645`; counters are incremented only when `controller is not None` (`471-473`). Root regression evidence below. |
| Stay out of `noise_floor` import closure | **Pass** | `noise_floor.py` imports `gpu_identity`, `isolation`, `node_template`, `outcome`, and `runner`, not `campaign_v2_diff` or `controller_v2_diff`; `trackg/__init__.py` imports neither. The candidate adds a direct closure test at `test_trackg_d3c_c1.py:326-330`. |
| Malformed contracts fail closed | **Partial / fail** | Ordinary bad actions, charges, seeds, non-finite values, and missing E1 state are rejected. Mutable context and post-call hash rebinding bypass the intended binding; M2/M3. |

## Findings

### M1 (blocking) — E1 exposes the live incumbent, allowing out-of-diff run-input mutation outside integrity coverage

**Where.** `E1Context.incumbent_path` is the campaign's live `incumbent_dir`
(`controller_v2_diff.py:436-438`). The same object is passed to the provisional runner
(`campaign_v2_diff.py:463-466`) and to every verify runner (`544-549`). The frozen
dataclass does not make the directory read-only.

**Concrete path.** `decide_e1` can add `sitecustomize.py` (or modify/add an uncovered
config/data file) under `context.incumbent_path` and return a normal `execute` decision.
The E1 input hash contains path strings and the editable/frozen provenance hashes, not a
complete tree manifest. `code_state_hashes` hashes only editable files
(`diff_support.py:315-336`), and `frozen_file_hashes` visits only declared frozen paths
(`isolation.py:207-233`). A new uncovered file therefore changes neither check. The
runner copies the whole incumbent (`runner.py:202`) but checks only the frozen pin and
the editable raw state before execution (`243-266`), so the new file reaches both the
provisional and verify working copies.

This can change executed behavior, not merely metadata. For example, a proposal may
legitimately edit `train.py` to read the already-present `config.yaml`; E1 can then
change `config.yaml` while leaving every hashed editable/frozen file untouched. The
normal runner applies the declared `train.py` diff and executes it against the
controller-modified config, and the same hidden input is used by candidate verify
runs. New startup-hook names such as `sitecustomize.py` are also outside the hash
coverage; the diff layer itself explicitly treats `sitecustomize`/`usercustomize` as
always-dangerous new modules (`diff_support.py:398,449-456`), but the controller path
bypasses that diff rule entirely.

Covered editable-code mutations are caught by `expected_incumbent_state`, and covered
frozen mutations are caught by the pin. The bypass is specifically new/uncovered files
or other files outside both declarations. The synthetic fixture already contains an
uncovered `config.yaml` (`tests/trackg/fixtures.py:84-94`), so the condition is not
hypothetical for the test node shape.

**Impact.** Violates the module's own “controllers only return decisions” contract
(`controller_v2_diff.py:25-28`), the declared-diff scope, and evaluated-state safety. It
can alter provisional and verified behavior without a corresponding diff or integrity
STOP.

**Required fix.** Do not expose the live run incumbent. Give the controller a separate
immutable snapshot/content view, or pin and run from a verified immutable snapshot.
Bind a complete tree manifest (including new files and symlinks) before and after the
callback, and make the runner consume the pinned snapshot. Add a test in which E1
changes an uncovered file read by the proposal (and separately adds a new uncovered
file) and prove either that it cannot reach a run or that the campaign STOPs before
any worker.

### M2 (blocking) — The E1 forecast is shallow-copied and can change before the keep rule

**Where.** `_json_copy` validates JSON but only does `dict(value)`; it does not copy
nested lists/dicts (`controller_v2_diff.py:63-71`). `D3CDecision.forecast` and `detail`
use that helper (`157-169`), and `E2Context.forecast` returns the E1 decision's mapping
directly (`320-322`). The ledger's E1 decision is another shallow `dict` of the same
nested objects (`171-174`; `campaign_v2_diff.py:659`).

**Concrete path.** A controller can do either of these without any harness error:

1. Retain the nested forecast object returned at E1 and mutate it during the worker run;
   the after-verify E2 context and keep rule then see the changed forecast.
2. In `decide_e2`, mutate `context.e1_decision.forecast` in place and return `continue`.
   The keep rule is called immediately with that same E2 context and sees the changed
   value. The ledger's `control.e1.forecast` changes with it because the nested objects
   are shared.

`D3CDecision.input_hash` binds the supplied context, not the decision's forecast payload.
There is no immutable E1 forecast digest to compare at E2 or keep time.

**Impact.** Directly violates the C1 requirement that E2/keep use the same E1 forecast.
It also allows the in-memory ledger entry to diverge from the already-written JSONL
bytes if a retained nested object is mutated after append.

**Required fix.** Deep-copy/freeze the forecast at the E1 boundary and preserve a
canonical private copy for E2 and keep. Bind the decision payload (including forecast)
by digest. Add tests that mutate a retained nested forecast during E2 and assert both
that keep sees the original value and that the ledger remains unchanged.

### M3 (blocking) — Mutable E1/E2 contexts can be rebound after mutation because the hash is computed only after the callback

**Where.** E1 history/node/diff-application, E2 outcome/run, verify pair records, and
planned runs are all shallow-copied mappings inside frozen dataclasses
(`controller_v2_diff.py:201-210,235-249,278-279,301-335`). `ask_controller` invokes the
controller first and only then validates the returned decision and compares
`decision.input_hash` with `context.input_hash()` (`campaign_v2_diff.py:442-452`). It
never records a pre-call hash or checks that the context was unchanged.

**Concrete paths.**

- `decide_e1` can mutate `context.diff_application["status"]` or a provenance hash,
  then return `D3CDecision(..., input_hash=context.input_hash())`. The mutated context
  is accepted even though execution still uses the original `recount.text`.
- `decide_e2` can mutate `context.provisional_outcome["value"]` or a verify pair's
  nested run record, then bind the decision to the mutated context. The keep rule can
  decide on falsified outcome/verify data while the campaign still promotes the
  original provisional `outcome.value` and `result.code_dir`.

The same issue applies to a keep rule that mutates its context before returning.

**Impact.** Breaks the intended input-hash binding and fail-closed contract. The hash
proves only that the decision matches the context as it exists **after** the callback,
not that the controller consumed the harness-supplied state unchanged.

**Required fix.** Make contexts recursively immutable, or keep private canonical copies
and compare a pre-call digest/payload after the callback. Reject any mutation before
using the decision. Pass the keep rule a canonical E2 view that E2 cannot alter. Add
negative tests for E1 provenance mutation, E2 outcome mutation, verify-record mutation,
and a plain wrong `input_hash`.

### M4 (major) — The retained E1 candidate snapshot is mutable and unverified; it is evidence-only, not execution state

**Where.** `prepare_e1` copies the applied working tree to `candidate_path`
(`controller_v2_diff.py:411-426`) and exposes that path in `E1Context`
(`177-220`). The campaign records the path and application provenance
(`campaign_v2_diff.py:656-657`) but never hashes or verifies the retained snapshot after
the controller call.

**Concrete path.** `decide_e1` can overwrite or delete `candidate_path/train.py`. The
E1 input hash is unchanged because it contains the path string and the original
application hashes, not the snapshot's current bytes. E2 and the ledger then retain a
path whose contents no longer match `diff_application.provenance`.

**Execution impact: none in C1 as written.** Both the provisional runner and verify
runner rebuild from `incumbent_dir` plus `diff_text`; neither reads `candidate_path`
(`campaign_v2_diff.py:463-466,544-549`). Therefore this finding does **not** claim that
candidate-snapshot mutation changes the executed/verified code state. It invalidates
the retained audit evidence and would contaminate any later C4 featurizer or replay
that trusts `candidate_path`.

**Required fix.** Retain a complete snapshot manifest/hash in the E1 context and ledger,
verify it after callbacks and before E2/keep, and expose a read-only/private snapshot
rather than a mutable canonical path. Add a test that tampers with the candidate
snapshot and requires a contract STOP or proves the canonical evidence is unaffected.

### M5 (major) — Verify infrastructure STOP loses the controller/proposal context from the ledger

**Where.** `stop_verify` appends a new sparse line containing only schema, step,
decision, error, provisional `runs`, `verify`, incumbent, and best
(`campaign_v2_diff.py:529-535`). The original step `entry` is never appended when the
exception is raised. That entry contains the manager call, proposal, diff recount,
E1 candidate path, diff application, `control.e1` (including the forecast),
`control.e2` (including the verify request), and final outcome
(`618-628,656-686`).

**Impact.** The required no-retry infrastructure STOP preserves the run records and
actual charge, but not the decision chain that caused verification. An auditor cannot
reconstruct why the four-run action was requested or which E1 forecast was in force.
The current test checks the verify block and run record only
(`test_trackg_d3c_c1.py:218-235`). `stop_controller` has the same sparsity problem for
failures before `entry["control"]` is populated (`campaign_v2_diff.py:435-440`).

**Required fix.** Append the complete step entry once, with STOP fields and the actual
accounting snapshot, including `manager_call`, `proposal`, `diff_application`,
`e1_candidate_path`, and `control`. Add a test asserting that a verify-infrastructure
STOP line contains the E1 forecast and E2 verify decision.

### m1 (minor) — `VerifyResult` validates counts but not the planned-run/pair binding

`VerifyResult.__post_init__` checks r, seed count/distinctness, pair seed order, four
planned runs, and charge four (`controller_v2_diff.py:267-279`). It does not check that
planned run IDs, roles, pair indices, and seeds match the declared pairs, nor that pair
records carry the expected executed/charged/role/seed fields. The campaign-generated
path is correct, so this is non-blocking for C1, but direct contract construction is
weaker than “malformed contracts fail closed.” Validate the full canonical plan and
record shape.

### m2 (minor) — `verify_seeds` accepts unordered iterables despite requiring a declared sequence

`validate_verify_seeds` calls `tuple(seeds)` after rejecting only `None`, strings, and
bytes (`controller_v2_diff.py:348-361`). Sets, dict keys, and generators are accepted,
so a nominally unordered declaration can become the seed order. Require an ordered
sequence (for example list/tuple) and add set/dict/generator rejection tests.

## Checks that passed

- **Exact target and hygiene.** The candidate tip is the direct child of the requested
  base; `git diff --check` is clean; the review worktree began at the exact tip.
- **Double apply-check / evaluated-state safety.** `apply_diff` only calls
  `evaluated.check`; it does not register (`diff_support.py:577-593`). Registration is
  performed by `WorkingCopyRunner` after a non-infrastructure outcome
  (`runner.py:320-325`). The E1 preflight therefore does not mark the candidate as
  evaluated, and the normal runner repeats the check on a fresh working copy with the
  same registry. Verify runs pass `evaluated=None`, `register_evaluated=False`, and
  `keep_code_snapshot=False` (`campaign_v2_diff.py:544-549`).
- **Baseline and retry accounting.** On the controller path, every executed baseline,
  provisional retry, and verify run increments `worker_runs_used`
  (`campaign_v2_diff.py:471-473,559-561`). The manager call is charged before `propose`,
  including invalid proposals, transport STOPs, and E1 skips (`608-611`). The E1 budget
  after a successful baseline reports one worker run; retries are included in later E2
  budgets. The nominal `execute=1` decision charge is not a cap on legacy infrastructure
  retries; actual runs are counted separately.
- **Completed verify.** The declared seeds are exactly two distinct non-negative
  integers; each pair runs candidate then incumbent with both train and split seed set
  to the declared seed; four planned runs are recorded; all four are charged; no
  infrastructure rerun loop is entered. The first infrastructure loss STOPs and
  preserves the actual charge and run record (`test_trackg_d3c_c1.py:180-235`).
- **Keep-rule replacement.** The controller path never calls `better`; the legacy
  comparison remains only in the no-controller branch (`campaign_v2_diff.py:629-645`
  versus `702-711`). The candidate test demonstrates a keep of a worse provisional
  value through the injected rule (`114-158`).
- **No-controller shape.** The new counters are guarded by `controller is not None`,
  and the old branch has no `control`, `verify`, `diff_application`, or
  `e1_candidate_path` keys (`238-246`).
- **Import closure.** Static import inspection and the candidate's subprocess test
  agree that `controller_v2_diff` is outside `noise_floor`'s import closure.

## Root-attributed test evidence (not rerun by this reviewer)

The coordinator/root reported:

- C1-only: **23 passed**.
- Final focused suite: **133 passed, 2 skipped, 3 deselected in 7.54 s**.
- The three deselections are pre-existing host/dependency failures: two
  `os.sched_getaffinity` paths on macOS and one missing `langchain_openai`.
- The first matched base full-suite attempt stopped at a pre-existing collection error
  in `tests/test_legacy_noop_skip.py` (`ModuleNotFoundError: src.autoresearch_worker`);
  root restarted with `--continue-on-collection-errors`, matching prior Paper B
  harness-suite practice.

The matched full-suite comparison is **pending**: root reports that the base suite is
still running, and no matched tip full-suite result has been supplied. The focused tip
counts above are not presented as a full-suite result. The NOT ACCEPTED verdict rests on
the code findings above and does not depend on a test-count difference.

## Disposition

**NOT ACCEPTED.** Remediate M1–M5 and add the named regression tests, then submit a new
exact tip for independent re-review. m1/m2 should be fixed or explicitly dispositioned.
No accepted binding is published. This review-only branch was not pushed.
