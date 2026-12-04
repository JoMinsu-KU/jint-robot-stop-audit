Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay
Journal of Intelligent & Robotic Systems | Online Resource 7
Corresponding author: Namhyun Yoo, Kyungnam University (hyun43@kyungnam.ac.kr)

Release name: ESM_7.zip. Historical source: JINT_Cell_Stop_Replay_Evidence.zip.
Offline check: extract this ZIP to its own directory, open a terminal there and run

    python -I -B verify.py

Direct equivalent: python -I -B validate.py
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

Native Isaac Sim 4.5 replay of all 20 natural development stops of the cell-specific policy.
Offline, extract to a fresh folder and run python -I -B validate.py (Python 3.10+).
The archived raw, public/base, augmented input and state at every original prefix and all 88 native continuation
receipts, observations and complete private snapshots are included. Hashes commit to the replay comparison.
Two independent physical resets were checked at acquisition. The offline verifier checks archived hash equality
and recomputes all 88 transition verdicts, terminal facts, and actual budgets without a simulator. It does not rerun
physics. Per-case original episode SHA and metadata are in episodes/; the local source map and pre-run protocol
fingerprints are in index.json. The two read-only numeric proof modules are byte-identical to the native modules.
The two verifier classes are exact extracted class definitions, with minimal module imports and stable_min_ticks=12.
Only within-reset identity strings are aligned when comparing across resets. No plant safety claim is intended.
