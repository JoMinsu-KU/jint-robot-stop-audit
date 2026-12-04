Assessing Task Recoverability at Robot-Initiated Stops Using Simulation Replay
Journal of Intelligent & Robotic Systems | Online Resource 4
Corresponding author: Namhyun Yoo, Kyungnam University (hyun43@kyungnam.ac.kr)

Release name: ESM_4.zip. Historical source: JINT_Methods_Code.zip.
Offline check: extract this ZIP to its own directory, open a terminal there and run

    python -I -B verify.py

Direct equivalent: python -I -B smoke.py
Requires Python 3.10+ with NumPy and SciPy installed.
EDITION.json identifies the historical ZIP and the exact delivery edits. Archived evidence retains its original bytes.

Reading the historical field and directory names
  natural: sampled, unprescribed decisions of the transferred policy (B1) in the manufacturing development cohort.
  forced: prescribed-action controls, analyzed separately from spontaneous choices.
  cell_pinn: cell-adapted policy operating with predictor-augmented public inputs.
  frozen_error / sync_error: the original tabletop error reset / the same scene with controller caches refreshed.
  frozen_clean / open_clean: the original nominal reset / its open-gripper settling variant.
  warrant: local permission to stop under the recorded contract; recoverability is adjudicated from continuations.

Resource-specific instructions

# Methods accompanying the decision-time recovery audit

This package contains both fixed reference selectors, their actual public inputs, the public tabletop execution pipeline and its recorded environment versions. Online Resource 2 reproduces the manuscript tables with the Python standard library. Online Resource 7 reproduces the completed cell trajectories' outcome checks from recorded poses and contacts. This methods archive complements those records.

## Inspecting the supplied inputs and selectors

* `prompts/system.txt` is the system instruction for the frozen actor. `prompts/cell_base_public_view.json` and `prompts/cell_stop_public_view.json` contain the two actual four-field actor payloads. Each contains its visible tool descriptions, JSON argument schemas, observations, history and goal. `prompts/tabletop_stop_view.json` is the frozen projection of the last public view of public error scene 0040. `policy_b/frozen_source/policy.py` contains the actual system/user message serialization and chat-template call. The public actor never receives the case identifier or later intervention result in those messages.
* `cell/selector.py` contains the manufacturing selector and its actual helpers extracted verbatim from the recorded module versions. `cell/provenance.json` identifies the source modules, original digests and extracted definitions. `study_b/skills.py` contains the full public tabletop selector and the shared physical macro. Both controllers can be run directly on their respective recorded views.
* `geometry/` contains the 16-configuration design, two independent segment tests and the expected 96 pairwise edge checks. `revision_02/branch_probe/roster.json` links the original, public-task policy prefix and earlier intervention for all 106 later stops, including the case with two successful first actions.

Run `python -I -B smoke.py` in an extracted copy with NumPy and SciPy installed. The check rehashes the files, verifies both historical freezes, executes both selectors, re-renders the public projection and reruns the geometry experiment in a fresh temporary directory. It requires no network, GPU, model weights or simulator. `MANIFEST.json` lists the SHA-256 of each payload.

## Re-running physics on the released tabletop data

The paired study used Windows and Python 3.10.18 for MuJoCo. `study_b/requirements_win310.lock` gives the simulator environment dependencies. For a fresh installation, `python -B study_b/prepare_inputs.py NEW_EMPTY_DIRECTORY --bootstrap-python PATH_TO_PYTHON_310` retrieves the pinned public sources and the listed data archives, checks the data digests, and creates a separate virtual environment. This command needs network and storage. The official evaluator's raw environment fingerprint did not match the research installation. The reported paired results concern the documented local reconstruction.

Set `JINT_RB_ROOT` to the prepared data directory, and `JINT_SIM_PYTHON` to the Python interpreter under its `venv/Scripts` directory. From the root of the extracted package:

    python -B run_public.py rule original-error --run rule_one --start 40 --count 1
    python -B run_public.py rule refreshed-error --run refresh_one --start 40 --count 1

The same entry point accepts `original-clean` and `open-clean`, and has explicit limits of 240 error scenes or 50 clean seeds per reset. Each invocation writes under its own run directory. For a native stop-state spot check, use the simulator interpreter to run `check_0040.py`. It replays the original policy prefix at case 0040 and tests the bread- and observation-first branches, including the state digest and residual allowance. To rerun the original five-way branches for all 106 stops, run `revision_02/branch_probe/probe.py --shards 1 --shard 0` with the same interpreter and prepared data. The archived public actor traces and prior reference interventions needed for that command are supplied here. A raw simulation or reconstruction mismatch raises an error.

## Running model inference with a permitted checkpoint

The public Qwen base revision is `cdbee75f17c01a7cc42f958dc650907174af0554`. The internal selected adapter and its selection receipt must be supplied separately by an authorized holder. The historical model runtime used Python 3.11.13, PyTorch 2.7.0 with CUDA 12.8, Transformers 4.55.2 and PEFT 0.17.1. Set `JINT_ACTOR_PYTHON`, `JINT_QWEN_BASE`, `JINT_B1_ADAPTER` and `JINT_B1_SELECTION` to the local actor interpreter, base snapshot directory, adapter directory and selection receipt, respectively. The GPU actor requires bfloat16 support. Then use `python -B run_public.py b1 original-error --run b1_one --start 40 --count 1`. The loader checks the expected base and adapter bytes, effective policy identity, and selection. The portable launcher passes explicit runtime locations. Historical source files remain byte-for-byte intact so that the original freeze checks remain meaningful. No hosted API or external account is needed by either controller.

The authors' source study retains the full manufacturing scene and model assets under controlled access. This local review archive does not grant redistribution rights for those assets and has no public DOI.
