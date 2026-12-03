# Can the Robot Still Finish?

Experiment code, inputs and results for *Can the Robot Still Finish? Auditing Recovery at the Decision to Stop* (JINT manuscript, Revision 4.1). The study asks whether a robot could still finish an order **at the moment its policy stopped**. The audit reconstructs the stopping state, preserves the remaining tool calls and time, and checks which continuations reach the goal.

## Reproduce the reported results

From the repository root, use Python 3.12 with the two dependencies below. The checks were tested with Python 3.12.7, NumPy 1.26.4 and SciPy 1.13.1. All seven checks run offline once the dependencies are installed.

```shell
python -m pip install -r requirements.txt
python -B reproduce.py
```

The runner checks every archived file against [the supplement fingerprints](provenance.json), executes seven independent checks and compares their outputs with the committed [result files](results/). Success ends with `All 7 result files match.` These checks use stored observations, actions, state and simulator receipts. They do not launch simulators, run inference or train a policy.

## Findings

| Experiment | Observed outcome |
|---|---|
| Manufacturing cell, 20 later stops by the cell-specific policy | Continuations completed 12 orders. At the original stop, the fixed route graph excluded completion in 4 cases. The other 4 remained unresolved. [Replay](results/cell_replay.json) · [decision evidence](results/stop_decisions.json) |
| Public tabletop manipulation, 54 later stops under the original error-state initialization | 1 stop had a witnessed recovery, 14 could not finish within the available tools and budget, and 39 remained unresolved. Of the 9 orders completed by the reference controller **from reset**, only 1 also had a completion witnessed **from the stop**, 4 were ruled out, and 4 remained open. [Budget audit](results/public_budget.json) |
| Short-horizon tabletop search | Across the evaluation conditions, 27 stops qualified for exhaustive continuation. The simulator executed 863 admissible programs without a completion. The two error initializations reuse the same scenes. [Per-stop results](results/public_budget.json) |
| Changed manufacturing-cell geometry | On six simulated layouts using the fixed controller, 3 orders completed, 2 stopped after a documented blockage and 1 violated a collision constraint. [Layouts, paths and contacts](results/native_layouts.json) |
| Observation and tool-description probes | In 4 paired layouts, a nine-beam range scan distinguished the inputs. Both adapted policies still stopped in all 8 later scanned decisions each; the transferred policy also stopped in all 8 scanned reset decisions. These were single next-action measurements with frozen weights. [Later decisions](results/decision_probes.json) · [initial decisions](results/initial_sensor.json) |

## Code and records

Each directory below contains the unpacked files of one supplementary experiment. The original filenames and bytes allow the historical freeze and replay checks to run.

| Directory | Contents |
|---|---|
| [methods](experiments/methods/) | Fixed selectors, public actor views, shared manipulation skills, simulator launcher, pinned input preparation, geometry and original branch drivers |
| [stop_decisions](experiments/stop_decisions/) | Stop evidence and reason-level records, matched controls, public case 0040 and table reconstruction |
| [cell_replay](experiments/cell_replay/) | Twenty manufacturing stop prefixes, independent predicates and 88 recorded continuation calls |
| [decision_probes](experiments/decision_probes/) | Scan implementation, actor inputs and 72 single-decision generations |
| [initial_sensor](experiments/initial_sensor/) | Paired reset observations and 16 single-decision generations |
| [native_layouts](experiments/native_layouts/) | Six physical layout runs, 27 recorded actions, geometry, contacts and verdicts |
| [public_budget](experiments/public_budget/) | Paired action histories from 1,160 tabletop evaluation episodes, exhaustive-search driver, 863 individual branch records and per-stop budgets |

The [acquisition code](acquisition/) contains the stop replay, physical layout and model-decision routines. Run `python -B -m acquisition.check_records` to compare their reconstructed inputs, stop prefixes and geometry against the stored measurements. Its documentation identifies the simulator, policy runtime and assets needed to collect new measurements.

## Rerun public tabletop physics

The offline verifier treats `experiments/` as a fixed snapshot. Make a working copy for fresh simulator outputs. Prepare the versioned dataset and simulator environment following the [methods instructions](experiments/methods/README.md), then set `JINT_RB_ROOT` and `JINT_SIM_PYTHON` to their local paths. The example below runs the fixed rule on one original-error scene.

```shell
python -c "import shutil; shutil.copytree('experiments/methods', 'local-runs/methods')"
cd local-runs/methods
python -B run_public.py rule original-error --run case_0040 --start 40 --count 1
```

The public inputs come from [ErrorRecoveryBenchmark](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark), its [released dataset](https://huggingface.co/datasets/ErrorRecovery/ErrorRecoveryBenchmark) and the [MimicGen source data](https://huggingface.co/datasets/amandlek/mimicgen_datasets). The paired physics results are from the documented local reconstruction. Its raw XML fingerprint differed from the official benchmark fingerprint.

The full manufacturing scene, licensed assets and selected policy adapter are held separately. A new Isaac Sim run requires access to the scene and assets. Repeating adapted-policy inference also requires the original checkpoint and selection receipt. Some frozen scripts retain the generic drive defaults from the acquisition machine. Use the documented launcher settings on a new host.
