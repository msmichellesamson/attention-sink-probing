"""Experiment: Control probe: BOS vs matched non-sink positions.

Question: Is the above-chance layer-0 probe accuracy on BOS actually a
sink-role signal, or just a positional-embedding artifact that any fixed
position would exhibit?

Method: Using Pythia-160m on a small WikiText sample, we extract residual
stream activations at three positions per sequence: BOS (pos 0), pos 1,
and a random mid-sequence position. We then train three logistic-regression
probes per layer:
  (a) BOS-sink vs BOS-nonsink  (replicates the main finding)
  (b) pos-0 vs pos-1          (pure positional control, no sink label)
  (c) pos-1 vs random-mid     (another positional control, neither sinks)

If the layer-0 BOS signal is purely positional, controls (b)/(c) should
match probe (a) at layer 0 and the gap should widen later. If BOS is
already role-specific at layer 0, (a) should exceed controls even early.

Outputs (under experiments/bos-vs-nonsink-position-control/):
  - results.json         per-layer accuracies and gap metrics
  - accuracy_curves.png  plot of the three probes across layers
  - findings.md          short narrative of what happened
"""

from __future__ import annotations

import json
import os
import random
import sys
import traceback
from pathlib import Path

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SLUG = "bos-vs-nonsink-position-control"
OUT_DIR = Path("experiments") / SLUG
MODEL_NAME = "pythia-160m"
N_SEQS = 100
SEQ_LEN = 128
# Attention-sink detection threshold: a head "sinks" to BOS at a position if
# its attention weight to pos 0 exceeds this fraction averaged across heads.
SINK_HEAD_FRACTION = 0.3  # fraction of heads needed to call sequence "BOS-sink"
SINK_ATTN_THRESHOLD = 0.3  # per-head attention weight to BOS to count as sinking


def set_torch_seed():
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def load_texts(n_seqs: int) -> list[str]:
    from datasets import load_dataset
    print(f"[step 1/5] loading WikiText-103 sample (target {n_seqs} sequences)...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    texts = []
    for row in ds:
        t = row["text"].strip()
        if len(t) < 400:  # need enough tokens
            continue
        texts.append(t)
        if len(texts) >= n_seqs * 3:  # over-sample in case some tokenize short
            break
    print(f"  collected {len(texts)} candidate texts")
    return texts


def build_model():
    import torch
    from transformer_lens import HookedTransformer
    print(f"[step 2/5] loading model {MODEL_NAME} on CPU...")
    model = HookedTransformer.from_pretrained(MODEL_NAME, device="cpu")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"  n_layers={model.cfg.n_layers} d_model={model.cfg.d_model} n_heads={model.cfg.n_heads}")
    return model


def tokenize_batch(model, texts, seq_len, target_n):
    """Return a (target_n, seq_len) LongTensor of token ids, prepended with BOS."""
    import torch
    toks_list = []
    for t in texts:
        ids = model.to_tokens(t, prepend_bos=True)  # (1, L)
        ids = ids[0]
        if ids.shape[0] < seq_len:
            continue
        toks_list.append(ids[:seq_len])
        if len(toks_list) >= target_n:
            break
    if len(toks_list) < target_n:
        print(f"  warning: only got {len(toks_list)} sequences at length {seq_len}")
    toks = torch.stack(toks_list, dim=0)
    print(f"  token batch: {tuple(toks.shape)}")
    return toks


def collect_activations_and_sinklabels(model, tokens):
    """
    Run the model once, caching residual stream per layer and attention
    patterns. Returns:
      resid: list of tensors, one per layer (N, SEQ_LEN, D)  -- CPU numpy
      is_bos_sink: (N,) bool array -- whether this seq exhibits BOS sinking
                   in its later layers (averaged across heads & layers)
    """
    import torch

    N = tokens.shape[0]
    n_layers = model.cfg.n_layers

    # Names of hooks we want
    resid_hook_names = [f"blocks.{i}.hook_resid_post" for i in range(n_layers)]
    # Also grab layer 0 pre-block input (embeddings) for layer-0 probe
    # We'll treat "layer 0" as embeddings (pre-block 0), and layers 1..n_layers
    # as resid_post of blocks 0..n_layers-1. So n_probe_layers = n_layers + 1.
    attn_hook_names = [f"blocks.{i}.attn.hook_pattern" for i in range(n_layers)]

    all_resid = {name: [] for name in resid_hook_names}
    all_embed = []
    # For sink detection we only need later-layer attention; average attn to pos0.
    sink_attn_to_bos = []  # list of (N_batch, L_layers, SEQ_LEN) averaged over heads

    print(f"[step 3/5] forward passes to cache activations (N={N})...")
    BATCH = 8
    for start in range(0, N, BATCH):
        end = min(start + BATCH, N)
        batch = tokens[start:end]
        with torch.no_grad():
            _, cache = model.run_with_cache(
                batch,
                names_filter=lambda n: (n in resid_hook_names)
                or (n in attn_hook_names)
                or (n == "hook_embed"),
            )
        # embeddings: (b, S, D)
        all_embed.append(cache["hook_embed"].cpu().numpy())
        for name in resid_hook_names:
            all_resid[name].append(cache[name].cpu().numpy())
        # attention: cache[attn_name] shape (b, n_heads, S_q, S_k)
        # we want average over heads of attention from each query position to key=0 (BOS)
        per_layer = []
        for name in attn_hook_names:
            attn = cache[name].cpu().numpy()  # (b, H, S, S)
            attn_to_bos = attn[..., 0]  # (b, H, S) attention paid to key pos 0
            attn_to_bos_mean = attn_to_bos.mean(axis=1)  # avg over heads -> (b, S)
            per_layer.append(attn_to_bos_mean)
        # stack layers: (L, b, S) -> transpose to (b, L, S)
        per_layer_arr = np.stack(per_layer, axis=0).transpose(1, 0, 2)
        sink_attn_to_bos.append(per_layer_arr)
        print(f"  batch {start}-{end} done")

    embed = np.concatenate(all_embed, axis=0)  # (N, S, D)
    resid_by_layer = [np.concatenate(all_resid[name], axis=0) for name in resid_hook_names]
    # Prepend embeddings as "layer 0"
    activations = [embed] + resid_by_layer  # length n_layers+1
    print(f"  total probe layers (incl. embed): {len(activations)}")

    attn_arr = np.concatenate(sink_attn_to_bos, axis=0)  # (N, L, S)

    # Sink label: use later half of layers, query positions > 0.
    # A sequence is "BOS-sink" if the mean attention weight paid to pos 0
    # (averaged over heads, over query positions 1..S-1, over the later-half
    # layers) exceeds SINK_ATTN_THRESHOLD.
    L = attn_arr.shape[1]
    later = attn_arr[:, L // 2 :, 1:]  # (N, L/2, S-1)
    seq_sink_score = later.mean(axis=(1, 2))  # (N,)
    is_bos_sink = seq_sink_score > SINK_ATTN_THRESHOLD
    print(
        f"  BOS-sink detection: {int(is_bos_sink.sum())}/{len(is_bos_sink)} "
        f"sequences flagged (threshold={SINK_ATTN_THRESHOLD})"
    )
    print(f"  sink score stats: min={seq_sink_score.min():.3f} "
          f"mean={seq_sink_score.mean():.3f} max={seq_sink_score.max():.3f}")

    return activations, is_bos_sink, seq_sink_score


def train_probe(X, y, seed=SEED):
    """Train logistic regression with stratified 5-fold CV. Return mean accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    if len(np.unique(y)) < 2:
        return float("nan")
    # Need at least 2 per class per fold
    counts = np.bincount(y.astype(int))
    n_splits = min(5, int(counts.min()))
    if n_splits < 2:
        return float("nan")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(X, y):
        pipe = make_pipeline(
            StandardScaler(with_mean=True),
            LogisticRegression(max_iter=1000, C=1.0, random_state=seed),
        )
        pipe.fit(X[tr], y[tr])
        accs.append(pipe.score(X[te], y[te]))
    return float(np.mean(accs))


def run_probes(activations, is_bos_sink, seq_len):
    """
    For each layer, train three probes:
      (a) BOS-sink vs BOS-nonsink      : X = act[:, 0, :], y = is_bos_sink
      (b) pos-0 vs pos-1 (positional)  : X stacked across both positions
      (c) pos-1 vs random-mid          : X stacked across pos1 and a random mid pos

    Mid position is chosen per-sequence from [10, seq_len-1] to avoid edges.
    """
    N = activations[0].shape[0]
    rng = np.random.default_rng(SEED)
    mid_positions = rng.integers(low=10, high=seq_len, size=N)  # (N,)

    results = []
    n_sink = int(is_bos_sink.sum())
    n_nonsink = int((~is_bos_sink).sum())
    can_run_a = (n_sink >= 2 and n_nonsink >= 2)

    print(f"[step 4/5] training probes across {len(activations)} layers...")
    print(f"  probe (a) feasible: {can_run_a} (sink={n_sink}, nonsink={n_nonsink})")
    for layer_idx, act in enumerate(activations):
        # act shape: (N, S, D)
        bos_feat = act[:, 0, :]              # (N, D)
        pos1_feat = act[:, 1, :]             # (N, D)
        mid_feat = act[np.arange(N), mid_positions, :]  # (N, D)

        # (a) BOS-sink vs BOS-nonsink on bos_feat
        if can_run_a:
            acc_a = train_probe(bos_feat, is_bos_sink.astype(int))
        else:
            acc_a = float("nan")

        # (b) pos0 vs pos1
        X_b = np.concatenate([bos_feat, pos1_feat], axis=0)
        y_b = np.concatenate([np.zeros(N, dtype=int), np.ones(N, dtype=int)])
        acc_b = train_probe(X_b, y_b)

        # (c) pos1 vs random mid
        X_c = np.concatenate([pos1_feat, mid_feat], axis=0)
        y_c = np.concatenate([np.zeros(N, dtype=int), np.ones(N, dtype=int)])
        acc_c = train_probe(X_c, y_c)

        results.append(
            {
                "layer": layer_idx,
                "acc_bos_sink_vs_nonsink": acc_a,
                "acc_pos0_vs_pos1": acc_b,
                "acc_pos1_vs_mid": acc_c,
                "gap_a_minus_b": (acc_a - acc_b) if not np.isnan(acc_a) else float("nan"),
                "gap_a_minus_c": (acc_a - acc_c) if not np.isnan(acc_a) else float("nan"),
            }
        )
        print(
            f"  layer {layer_idx:02d}: "
            f"a={acc_a:.3f} b={acc_b:.3f} c={acc_c:.3f} "
            f"gap(a-b)={results[-1]['gap_a_minus_b']:.3f}"
        )
    return results


def plot_curves(results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = [r["layer"] for r in results]
    a = [r["acc_bos_sink_vs_nonsink"] for r in results]
    b = [r["acc_pos0_vs_pos1"] for r in results]
    c = [r["acc_pos1_vs_mid"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(layers, a, marker="o", label="(a) BOS-sink vs BOS-nonsink")
    ax.plot(layers, b, marker="s", label="(b) pos 0 vs pos 1 (positional ctrl)")
    ax.plot(layers, c, marker="^", label="(c) pos 1 vs random-mid (positional ctrl)")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance")
    ax.set_xlabel("Probe layer (0 = embeddings, 1..N = resid_post of block i-1)")
    ax.set_ylabel("Probe accuracy (5-fold CV)")
    ax.set_title("BOS sink-role signal vs positional controls (Pythia-160m)")
    ax.set_ylim(0.3, 1.05)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def write_findings(results, sink_count, total, out_path):
    layers = [r["layer"] for r in results]
    a = np.array([r["acc_bos_sink_vs_nonsink"] for r in results], dtype=float)
    b = np.array([r["acc_pos0_vs_pos1"] for r in results], dtype=float)
    c = np.array([r["acc_pos1_vs_mid"] for r in results], dtype=float)

    def fmt(x):
        return "nan" if np.isnan(x) else f"{x:.3f}"

    early = 0
    late = len(results) - 1
    a_early, b_early, c_early = a[early], b[early], c[early]
    a_late, b_late, c_late = a[late], b[late], c[late]

    lines = []
    lines.append(f"# Findings: BOS vs matched non-sink positions\n")
    lines.append(
        "This is a self-check on the headline claim from the attention-sink probing "
        "work: a logistic probe can separate BOS activations from non-sink positions "
        "even at layer 0. The concern was that layer-0 above-chance accuracy might "
        "just reflect **positional embeddings** (any fixed position would look distinct) "
        "rather than a genuine sink role.\n"
    )
    lines.append("## Setup\n")
    lines.append(f"- Model: `{MODEL_NAME}` (CPU).")
    lines.append(f"- Data: {total} WikiText sequences of {SEQ_LEN} tokens.")
    lines.append(
        f"- Sink label: a sequence is 'BOS-sink' if the mean attention paid to "
        f"token 0 (avg over heads, later half of layers, query positions > 0) "
        f"exceeds {SINK_ATTN_THRESHOLD}. {sink_count}/{total} sequences flagged.\n"
    )
    lines.append("## Per-layer accuracy (headline)\n")
    lines.append("| layer | (a) sink vs nonsink | (b) pos0 vs pos1 | (c) pos1 vs mid |")
    lines.append("|------:|--------------------:|-----------------:|----------------:|")
    for r in results:
        lines.append(
            f"| {r['layer']} | {fmt(r['acc_bos_sink_vs_nonsink'])} | "
            f"{fmt(r['acc_pos0_vs_pos1'])} | {fmt(r['acc_pos1_vs_mid'])} |"
        )
    lines.append("")
    lines.append("## Reading the result\n")
    lines.append(
        f"- Layer 0 (embeddings): a={fmt(a_early)}, b={fmt(b_early)}, c={fmt(c_early)}."
    )
    lines.append(
        f"- Last layer: a={fmt(a_late)}, b={fmt(b_late)}, c={fmt(c_late)}."
    )

    # Interpretation heuristics
    interp = []
    if np.isnan(a_early):
        interp.append(
            "Probe (a) could not be evaluated because one of the sink/non-sink "
            "classes was too small on this 100-sequence sample. The positional "
            "controls (b)/(c) still inform us about what any probe would see "
            "just from position."
        )
    else:
        gap_early = a_early - max(b_early, c_early)
        gap_late = a_late - max(b_late, c_late)
        if gap_early > 0.05:
            interp.append(
                f"At layer 0 the sink-vs-nonsink probe beats the strongest positional "
                f"control by {gap_early:+.3f}. That is weak evidence that BOS already "
                f"carries role-specific signal at the embedding layer, not just a "
                f"generic 'position 0' fingerprint."
            )
        elif gap_early < -0.02:
            interp.append(
                f"At layer 0 the sink-vs-nonsink probe actually underperforms the "
                f"positional control by {gap_early:+.3f}. This is consistent with "
                f"the layer-0 signal being **mostly positional**, not role-specific."
            )
        else:
            interp.append(
                f"At layer 0 the sink probe and positional controls are within "
                f"{abs(gap_early):.3f} of each other. The honest read is that we "
                f"cannot distinguish a role signal from a position artifact at the "
                f"embedding layer with this sample size."
            )
        if gap_late > gap_early + 0.05:
            interp.append(
                f"The gap widens from {gap_early:+.3f} at layer 0 to {gap_late:+.3f} "
                f"at the final layer, which matches the hypothesis that the genuine "
                f"sink role emerges deeper in the network."
            )
        else:
            interp.append(
                f"The gap does **not** widen meaningfully with depth "
                f"({gap_early:+.3f} -> {gap_late:+.3f}). Either Pythia-160m is too "
                f"small to form the sink role cleanly, or the sink-label threshold "
                f"needs tuning, or the feature truly is dominated by position."
            )

    lines.append("")
    for s in interp:
        lines.append("- " + s)
    lines.append("")
    lines.append("## Limitations\n")
    lines.append(
        "- Only 160M params and 100 sequences. Results are directional, not conclusive."
    )
    lines.append(
        "- Sink label is a coarse threshold on average attention to pos 0. "
        "A per-head definition (as in Xiao et al., 2024) would be stricter."
    )
    lines.append(
        "- 'pos0 vs pos1' is an aggressive control: pos 0 has no left context at all, "
        "so some separability is mechanical. Control (c) (pos1 vs random mid) is the "
        "cleaner positional baseline."
    )
    lines.append(
        "- Logistic probes may miss nonlinear structure. An MLP probe could tell "
        "a different story."
    )
    lines.append("")
    lines.append("## Next steps\n")
    lines.append(
        "- Scale to a larger Pythia (410M / 1.4B) and more sequences to stabilize "
        "the sink/non-sink class balance for probe (a)."
    )
    lines.append(
        "- Replace the attention-threshold sink label with the per-head definition "
        "from the attention-sink literature."
    )
    lines.append(
        "- Add a third control: pos 1 vs pos 1 of a *shuffled* sequence, to probe "
        "whether content (not just position) drives the signal."
    )
    lines.append("")
    out_path.write_text("\n".join(lines))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_torch_seed()

    texts = load_texts(N_SEQS)
    model = build_model()

    tokens = tokenize_batch(model, texts, SEQ_LEN, N_SEQS)
    actual_n = tokens.shape[0]

    activations, is_bos_sink, sink_score = collect_activations_and_sinklabels(model, tokens)
    results = run_probes(activations, is_bos_sink, SEQ_LEN)

    print("[step 5/5] writing artifacts...")
    results_blob = {
        "slug": SLUG,
        "model": MODEL_NAME,
        "n_sequences": int(actual_n),
        "seq_len": int(SEQ_LEN),
        "sink_threshold": SINK_ATTN_THRESHOLD,
        "n_bos_sink": int(is_bos_sink.sum()),
        "n_bos_nonsink": int((~is_bos_sink).sum()),
        "sink_score_stats": {
            "min": float(sink_score.min()),
            "mean": float(sink_score.mean()),
            "max": float(sink_score.max()),
        },
        "per_layer": results,
        "seed": SEED,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results_blob, indent=2))
    plot_curves(results, OUT_DIR / "accuracy_curves.png")
    write_findings(results, int(is_bos_sink.sum()), int(actual_n), OUT_DIR / "findings.md")
    print(f"  wrote {OUT_DIR}/results.json")
    print(f"  wrote {OUT_DIR}/accuracy_curves.png")
    print(f"  wrote {OUT_DIR}/findings.md")
    print("done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: experiment failed: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)