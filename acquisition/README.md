# Manufacturing-cell acquisition

These components show how the paper's stop-state continuations, altered physical layouts and single-decision policy measurements were acquired. The seven packages under `experiments/` carry the frozen measurements and historical file checksums. This directory extracts the corresponding study drivers, without distributing the manufacturing scene or checkpoints.

## Inspect the inputs and geometry

From the repository root with Python 3.10 or newer:

```sh
python -B -m acquisition.check_records
```

Using the standard library, this command reconstructs the 72 matched actor inputs and 16 reset inputs, checks the normalized state and raw-observation digests at 48 prefix positions in 20 stopped episodes, and recomputes all six route geometries from the archived native USD measurements. It performs an offline consistency check. New simulation and policy inference require the dependencies below.

| Component | Operation and dependencies |
|---|---|
| `cell_stop.py` | `prefix` resets a controlled Isaac World and compares the private state, raw observation, public base view, actor input and applied-action receipts against the historical development prefix. `run_one` repeats the prefix and invokes the fixed reference selector within the remaining decision, simulation-time and wall-time budgets. Both require the matching PI-LAM runtime, native task/episode object store, profile, verifier and receipt ledger. |
| `layout_worker.py` | The historical USD scene adapter creates two translated waypoint prims and one static collision box. The worker reads their world-space bounds and exposes reset, step, observation and state operations. It requires Isaac Sim 4.5, the controlled PI-LAM v1.4 cell runtime importable as `pilam`, the authorized scene assets and its GPU lease. It reads its lease protocol from `PILAM_GPU_PROTOCOL`. |
| `native_layout.py` | `execute` runs the fixed public rule on an independently reset scene, records applied actions, contact and docking evidence, and evaluates the verifier under the original budgets. Its world, evidence store, and ledger are supplied by the caller. `measure` checks waypoint and collision-box geometry to 1 micrometre and enumerates the permitted routes. The six case specifications are in `experiments/native_layouts/index.json`. |
| `policy_step.py` | `actor_view` constructs exactly one actor-visible input. `sample_decision` performs one greedy decision with the admitted efficient-attention backend, 256 generated-token cap, and the original 8,192 or 12,288 context limit. Original-prompt tokens are checked, and a JSON Schema validator scores the output. Its return values are the full actor response and schema-validity flag. The caller supplies a verified actor, its expected effective identity, and a writable token-artifact directory. It implements the isolated decision probe and never dispatches the proposed tool. |
| `../experiments/decision_probes/observe_scan.py` | Original PhysX code for the nine-beam planar range scan. The beam settings and textual intervention are in the adjacent `plan.json`. The reset comparisons and their prompt tokens are in `../experiments/initial_sensor/reset_decisions.json`. |

The archived policy identity records under `experiments/decision_probes` include the base revision, adapter identities and numerical profile. Native acquisition used an RTX 4090, a separately admitted deterministic BF16 execution profile and original simulator/task and adapter artifacts. The components here assume those prerequisites are provisioned. Model loading, GPU scheduling and author-side private storage are outside this directory. The open tabletop simulator path has its own setup under `experiments/methods/`.

## Historical source provenance

The digests below identify the source files **before extraction**. Host launch scripts, machine paths, infrastructure logs, source checkpoints and asset files are omitted. Runtime imports were made portable. The decision routine factors out actor loading and combines the two original per-call loops. This directory is independent of the original episode hashes managed by the evidence packages. No native Isaac rerun or new model inference was performed in preparing this directory.

| Study source | Original SHA-256 |
|---|---|
| `revision_03/cell_stop_replay/probe.py` | `292034fa7ba17230fce858f53aabe968a4c0d8535365d9b17bb8f29d13408c0c` |
| `revision_04/diagnostics/native_layouts_retry/layout_worker.py` | `df60adbd6b03ec3f6820be05af0829baef9a6b530310666cee8ecc116d0a57ce` |
| `revision_04/diagnostics/native_layouts_retry/physical.py` | `6c09a7f45c28421e3de1813c18a9de51f12f159d694e099e5cce156dc7fe5af5` |
| `revision_04/diagnostics/infer.py` | `4808d9f6776b1e79f0f6819465b59e89075413ee5468834e4c8f6206721c38cb` |
| `revision_04/diagnostics/initial_probe.py` | `ae30ca24fc0d513c26cb2e239a67b6cf530685c9def22dd57f72e658b5f220cb` |
