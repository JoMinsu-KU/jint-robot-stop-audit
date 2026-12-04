# First manipulation receipts and adaptive continuation search

The stored stop roster pairs each forced pick with the endpoint of the subsequent **whole** reference-controller branch. The first row of the branch's continuation trace records when the first pick itself returned. The two times differ in 118 of 424 picks. Across 106 stopping decisions, 55 have all four first picks reach the deadline, while 102 have all four complete branches reach the deadline. A deadline on an observed branch does not, by itself, rule out other actions.

Extract `first_action_records.zip` into an empty folder and run `python -I -B verify_endpoints.py`. The archive includes the 424 immutable historical manipulation-first records, the original 530-entry digest manifest, the published stop roster and a case-level recount. The other 106 paths in that manifest started with an observation and are outside this recount. No simulator is needed for this check.

## Native replay

The simulator worker reconstructs the action prefix independently before each program. It compares the recorded public observations, preceding receipts, actual time charges and physical/controller digest. It exhausts breadth-first branches in the order milk, bread, cereal, can, observe. It stops once the independent goal succeeds, all admitted continuations are exhausted, or 5,000 programs have been attempted. An invalid replay leaves the stop unresolved in the absence of a witness. Wall-clock timestamps of distinct invocations naturally differ. Comparisons to old receipts cover the stop identity, actions, state and observation digests, simulator steps, task predicate and tool outcomes.

Use the recorded Windows MuJoCo and Sawyer environment to reproduce the native run. `--study` points to the preserved experiment source tree and `--public-budget` to the extracted budget evidence (Online Resource 3 in release v4.6). For a fresh reconstruction from archived files, unpack Online Resource 4 into a working directory, copy the first-action archive's `runs/` into `revision_02/branch_probe/runs/` there, and place its `branch_manifest.json` at `revision_02/branch_probe/result_manifest.json` in that private working copy. Set `JINT_RB_ROOT` to the directory containing the pinned evaluator, meshes, scenes and Sawyer source dataset.

The following arguments select an existing witness, an existing short-budget exclusion and one stop just above the 29-step threshold. Each accepts a named stopping decision, not an arbitrary partial trajectory.

```
python -B continuation_search.py run --study STUDY --public-budget PUBLIC_BUDGET --work OUTPUT --workers 3 --case frozen_error_0040 --case open_clean_0027 --case sync_error_0115
```

To inspect progress use the same path arguments with `status` in place of `run`. An invocation without case restrictions addresses all 106 stops, using verified per-program files already produced in the same output directory. The original manifest records the driver and input hashes and rejects changes before resuming. The complete-cohort acceptance test is separate from a successful restricted engineering run.
