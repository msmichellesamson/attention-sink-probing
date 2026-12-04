# Control probe: BOS vs matched non-sink positions (work in progress)

**Question.** Is the above-chance layer-0 probe accuracy on BOS actually a sink-role signal, or just positional-embedding artifact that any fixed position would exhibit?

**Status.** Script ran but did not finish cleanly: exit None (0.0s).

**What was tried.** Using Pythia-160m (fits CPU budget) and the existing WikiText sample (reduced to 100 sequences, 128 tokens), extract residual stream at three positions per sequence: BOS (pos 0), pos 1, and a random mid-sequence position. Run existing identify_sinks.py to label which sequences have BOS-as-sink. Train three logistic-regression probes per layer: (a) BOS-sink vs BOS-nonsink (replicates main finding at small scale), (b) pos-0 vs pos-1 activations (pure positional control, no sink label), (c) pos-1 vs random-mid (another positional control, neither is ever a sink). Compare per-layer accuracy curves to isolate role-signal from position-signal.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.
