Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay
Journal of Intelligent & Robotic Systems | Online Resource 8
Corresponding author: Namhyun Yoo, Kyungnam University (hyun43@kyungnam.ac.kr)

Release name: ESM_8.zip. Historical source: JINT_Native_Layout_Records.zip.
Offline check: extract this ZIP to its own directory, open a terminal there and run

    python -I -B verify.py

Direct equivalent: python -I -B recount.py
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

Extract this ZIP and run python -I -B recount.py. The six episodes reuse one LA01/C1 physical seed with independently authored waypoint corridors and static barriers. The program checks world-space USD geometry, independently computes allowed routes, reselects each of the 27 actions from its public input, then re-evaluates the frozen contact/docking/completion and stopping predicates from each recorded native state. The first six host-integration failures occurred at the observation readback interface and are recorded in index.json. This is a simulation rule-trajectory audit, not a learned-policy comparison.
