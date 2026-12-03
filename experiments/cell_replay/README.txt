Native Isaac Sim 4.5 replay of all 20 natural development stops of the cell-specific policy.
Offline, extract to a fresh folder and run python -B validate.py (Python 3.10+).
The archived raw, public/base, augmented input and state at every original prefix and all 88 native continuation
receipts, observations and complete private snapshots are included. Hashes commit to the replay comparison.
Two independent physical resets were checked at acquisition. The offline verifier checks archived hash equality
and recomputes all 88 transition verdicts, terminal facts, and actual budgets without a simulator. It does not rerun
physics. Per-case original episode SHA and metadata are in episodes/; the local source map and pre-run protocol
fingerprints are in index.json. The two read-only numeric proof modules are byte-identical to the native modules.
The two verifier classes are exact extracted class definitions, with minimal module imports and stable_min_ticks=12.
Only within-reset identity strings are aligned when comparing across resets. No plant safety claim is intended.
