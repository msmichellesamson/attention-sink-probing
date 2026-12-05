# Is layer-0 BOS probe accuracy just positional embedding? (work in progress)

**Question.** Does the above-chance layer-0 probe accuracy on BOS persist when we strip everything except positional embedding information?

**Status.** Script ran but did not finish cleanly: exit None (0.0s).

**What was tried.** Load Pythia-160m (CPU-friendly) via HuggingFace. For 200 WikiText sequences: (a) extract the layer-0 residual stream at BOS and at a fixed non-BOS position (e.g. pos 50); (b) extract the token-embedding-only component (W_E[token_id]) at the same positions; (c) extract positional-embedding-only component (W_E ignored, just pos info — approximated by zeroing token embed and running embed-only path, or directly using pos indicator). Train logistic regression probes to classify BOS vs non-BOS on each representation. Compare accuracies to isolate how much of the layer-0 signal is purely positional vs content-dependent.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.
