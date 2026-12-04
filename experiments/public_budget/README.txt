Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay
Journal of Intelligent & Robotic Systems | Online Resource 3
Corresponding author: Namhyun Yoo, Kyungnam University (hyun43@kyungnam.ac.kr)

Release name: ESM_3.zip. Historical source: JINT_Public_Budget_Audit.zip.
Offline check: extract this ZIP to its own directory, open a terminal there and run

    python -I -B verify.py

Direct equivalent: python -I -B budget_review.py
Requires Python 3.10+; only the standard library is used for the offline check.
EDITION.json identifies the historical ZIP and the exact delivery edits. Archived evidence retains its original bytes.

Reading the historical field and directory names
  natural: sampled, unprescribed decisions of the transferred policy (B1) in the manufacturing development cohort.
  forced: prescribed-action controls, analyzed separately from spontaneous choices.
  cell_pinn: cell-adapted policy operating with predictor-augmented public inputs.
  frozen_error / sync_error: the original tabletop error reset / the same scene with controller caches refreshed.
  frozen_clean / open_clean: the original nominal reset / its open-gripper settling variant.
  warrant: local permission to stop under the recorded contract; recoverability is adjudicated from continuations.

Resource-specific instructions

Public manipulation budget audit for the manuscript Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay

Unzip into an empty directory and run:
  python -I -B budget_review.py
For all stop-level results:
  python -I -B budget_review.py --output my_counts.json

Python's standard library is sufficient. No simulator or weights are required for the
recount. It checks the distribution files against SHA256SUMS and recomputes the
phase schedule, paired completion counts, observed manipulation duration groups,
all 106 residual budgets and classification for the 27 eligible short-horizon stops
from 863 independently reconstructed branch programs. Each native program records
its pre-stop controller/simulation digest, public-view digests, executed action,
charged endpoints, whole-task completion and time. The old four immediate-object
controls are included and matched. The two error initialization cohorts repeat the
same source scenes; they must not be treated as independent samples of scene difficulty.

frozen/skills.py is the exact shared low-level execution and public reference rule.
protocol.json is the prospectively saved plan for this exploratory search, dated
after the original policy results. native/budget_enumerate.py is its exact driver.
paired_calls.json contains all 1,160 original local evaluation episodes in paired
action-sequence form, with original file hashes. all_stops.json supplies selected
fields and digests from the earlier two-prefix reconstructions/five-first-action
experiment. Results are a deterministic finite-interface assessment on reconstructed
public-task states. Re-executing physics requires the pinned simulator installation,
the public assets and the prior stop-branch replication package.
