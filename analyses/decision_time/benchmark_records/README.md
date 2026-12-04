# Paired outcomes on the local tabletop reconstruction

Run `python -I -B recount.py` here to print the JSON in `results.json`. Both CSVs retain distinct controller success, source demonstration, severity, recovery group, initial inputs and strict-fingerprint flags for 240 error snapshots and 50 clean starts each. The scripts use only the provided derived scene records. Model weights and a simulator are not needed for this recount. To redraw the two diagnostic plots, install NumPy and Matplotlib and run `python -I -B plot_tables.py PATH_TO_EXISTING_OUTPUT_DIRECTORY`.

The pairing is by release scene or clean seed. Each roster uses the same two action-selection arms and physical skill. For sign flips, interchange controller labels once per whole source demonstration and enumerate all 1,024 assignments. Count absolute differences at least as large as observed. The auxiliary exact McNemar calculation treats individual scenes as independent. Both tests were specified after the paired counts were known.

## Sources

- [Released evaluation protocol](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/EVALUATION.md), sections 2–7. Section 4 invalidates runs with mismatched fingerprints. The local runs failed that check on all 240 released scenes under both restorations.
- [State assignment and cache refresh](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/error_benchmark/framework/env_wrapper.py#L320-L370) and [evaluation call](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/error_benchmark/scripts/training/eval_bc_rnn_error_scenes.py#L533).
- [Clean-start robot and settling](https://github.com/ErrorRecoveryBenchmark/ErrorRecoveryBenchmark/blob/88f6fedab46dd130a617e058f8d0d05a42c2ea3d/error_benchmark/scripts/training/eval_mimicgen_clean_start.py#L65-L95).
- [NeurIPS 2026 conference record](https://neurips.cc/virtual/2026/poster/139223) and [public study amendment](https://github.com/JoMinsu-KU/jint-robot-stop-audit/blob/008a7316e89352dd34d61c9f889dba55c6b71f44/experiments/methods/study_b/error_amendment.json). Only the two local macro-action systems supply the rates reconstructed by this code.
