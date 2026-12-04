# Protocol chronology

These times come from local project records dated 3 December 2026 UTC. They establish the recorded order of design decisions. The study had no external preregistration timestamp. Primary comparisons and subsequent analyses can be distinguished using the purpose and timing recorded in each file.

| Time (UTC) | Recorded decision | Source and SHA-256 |
|---|---|---|
| 09:57:24 | Freeze the model and selector for the primary tabletop comparison. | [freeze.json](experiments/methods/policy_b/freeze.json) · `71c9bb746e57514406262be78c64465206d8010f4108ffb52962c1e4609e3845` |
| 09:57:57 | Freeze the shared skills, budgets, scene split and primary contrast. | [freeze.json](experiments/methods/study_b/freeze.json) · `22fdb312e90d1688633bf96ed38cd90e10173062fb71ee32c81ca51795b70f90` |
| 10:03:02 | Add the open-gripper clean sensitivity using the original seeds. The record says some stock-rule results existed and the main nominal outcomes had yet to be inspected. | [clean_amendment.json](experiments/methods/study_b/clean_amendment.json) · `6b7d7108d48dccf7e4b75fd4e84c1e29112973e58155af1b12047ad0261e2c92` |
| 10:11:17 | Add the controller-refresh comparison after the original error-state rule cohort completed. The same 240 error scenes were reused. | [error_amendment.json](experiments/methods/study_b/error_amendment.json) · `e3c2cdf53f479fdccb70f893e9f021247c2e63b5b681c11b2265f3f6b5e6ceb9` |
| 10:14:29 | Record the exploratory single-rule continuation at observed stops. | [plan.json](experiments/methods/study_b/posthoc/plan.json) · `599b6de508c4546e8e4cce66066bad6f389dd3a19b6c0010fdc887c61092095b` |
| 12:34:13 | Record the five-first-action exploratory branch design. | [freeze.json](experiments/methods/revision_02/branch_probe/freeze.json) · `14e7f745320b9718ea1352ff374b45a15a6c0ce2199c72281fbbf478a0117dd1` |
| 13:13:11 | Fix the 20-stop cell replay population, matching variables and budgets. | [pre_run_protocol_public.json](experiments/cell_replay/pre_run_protocol_public.json) · `2a33a3b66732d58555300ae7dcaf9181b14c373e81eeeff0cb8e630d85ec6210` |
| 13:56:29 | Record the review-triggered short-budget enumeration before running its branches. | [protocol.json](experiments/public_budget/protocol.json) · `44dd1620770719f2fdd95f15e78071f73556f220b49a4e4664c3bdb18c0d519d` |
| 14:07:02 | Add the reset-time scan comparison after inspection of the later decision data. | [amendment.json](experiments/initial_sensor/amendment.json) · `ae6fd4305c9d063ff97e0c23fb8b5598dd0f7ea3593f15fb9605e8a13bcd83f7` |

The scan-only route classifier in [analyses/](analyses/) was devised during manuscript revision after inspection of the archived measurements. Its four layout-held-out folds reuse those measurements.
