Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay
Journal of Intelligent & Robotic Systems | Online Resource 5
Corresponding author: Namhyun Yoo, Kyungnam University (hyun43@kyungnam.ac.kr)

Release name: ESM_5.zip. Historical source: JINT_Decision_Probe_Records.zip.
Offline check: extract this ZIP to its own directory, open a terminal there and run

    python -I -B verify.py

Direct equivalent: python -I -B verify_decisions.py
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

Post hoc positive control for archived range scans
Keep the original download files ESM_5.zip and ESM_2.zip in the same parent directory.
From the extracted ESM_5 directory run:

    python -I -B scan_route_control.py ../ESM_5.zip ../ESM_2.zip --out my_scan_result.json

Compare with scan_route_results.json. The probe predicts the pre-defined route label from nine ranges after an attempted approach. It is a descriptive leave-one-layout-out check on eight archived decisions, with two distinct scans. The resulting actions were never dispatched. The script docstring also gives the equivalent historical source ZIP filenames.

This development experiment transmits the 12 original actor inputs, 8 new native range observations, model identifiers and 72 genuine greedy single-decision transcripts. Run python -I -B verify_decisions.py after extraction. The standard-library audit verifies contrasts, common prompts across models, original token IDs and output counts. Schema-validator results and simulator inputs are archived measurements; this script does not load model weights, repeat physics, or evaluate a modified policy's closed-loop success. No test set or training data is included.
