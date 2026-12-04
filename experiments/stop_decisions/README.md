Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay
Journal of Intelligent & Robotic Systems | Online Resource 2
Corresponding author: Namhyun Yoo, Kyungnam University (hyun43@kyungnam.ac.kr)

Release name: ESM_2.zip. Historical source: JINT_Review_Evidence.zip.
Offline check: extract this ZIP to its own directory, open a terminal there and run

    python -I -B verify.py

Direct equivalent: python -I -B review_replay.py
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

# Review evidence

Unzip this file into an empty directory. With Python 3.9 or newer, run:

    python -I -B review_replay.py

The script needs only the files here and the Python standard library. It first prints three tables from individual records: the manufacturing stop audit, the later rule interventions, and the five-first-action intervention. In empty cohorts, integer zero means there was no numerator/denominator. The corresponding conditional proportion is undefined. A fourth result recomputes the new Isaac stop interventions by condition and the updated disposition at issue. For each enrolled slot it reconciles the new state/observation digests to historical prefix hashes, inspects the charged actions, caps, wall-clock bounds and independent terminal fact flags. Rejected pre-existing comparator runs from the original recorded-trace adjudication remain historical evidence; new success at the same stopped state is recorded separately. For the matched example and decoding settings see supplementary information S4. The two reason_witness files retain all 54 original-error stop explanations and their cross-tabulation.

Each manufacturing record carries native decision clocks, the local predicate's geometric and retry inputs, and source SHA-256 digests. The status labelled warrant is a contract label. Its value alone does not certify that no alternative could finish the task. The separate actor and comparator digests cover the entire normalized source state and public view. The original equality comparison renamed only per-episode stage/part identifiers. Compare these digests plus the actual action prefixes, elapsed simulation time, call counts, final verdict and whole-episode wall-time bounds. A full historical simulator image is not included. The compact export permits a recount from hashed equality evidence; independently recomputing these hashes from full source states requires the controlled source archive.

The public evidence records every original controller terminal condition and its charged action sequence, plus the complete action/receipt traces of the eligible single-rule and five-choice interventions. A branch's completion bit is the recorded outcome from the simulator goal checker. The script verifies the exact residual budgets and the two replay digests, then checks that the control member of the five-action experiment reproduces the earlier rule trace. The historical policy stored the original public sequence but not every hidden controller variable at the stop; paired hashes describe the new reconstructions. The representative optional case_0040.json contains the original public observations, tool calls and independently recorded simulator predicate/coordinates. No simulator, model weights, private test rosters, original file paths or internet access are required to recount these tables. An independent rerun of the physics or model is a different operation.
