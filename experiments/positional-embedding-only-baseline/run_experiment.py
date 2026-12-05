"""Experiment: Is layer-0 BOS probe accuracy just positional embedding?

Question: Does above-chance layer-0 probe accuracy on BOS persist when we strip
everything except positional embedding information?

Method: On Pythia-160m, extract three representations at BOS (pos 0) and at a
non-BOS position (pos 50) across 200 WikiText sequences:
  (a) full layer-0 residual stream (token_emb + whatever the embed path adds),
  (b) token-embedding-only (W_E[token_id]),
  (c) positional-information-only (residual with token embedding zeroed out).
Train 5-fold CV logistic regression probes on each to classify BOS vs non-BOS.
If (c) ~ (a), the layer-0 "sink precursor" is largely positional, not content.

Outputs:
  experiments/positional-embedding-only-baseline/results.json
  experiments/positional-embedding-only-baseline/plot.png
Read results.json for the headline accuracies and the delta
(full_residual_acc - pos_only_acc). A small delta supports the hypothesis.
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

OUT_DIR = Path("experiments/positional-embedding-only-baseline")
MODEL_NAME = "EleutherAI/pythia-160m"
N_SEQUENCES = 200
MAX_LENGTH = 128
NON_BOS_POS = 50


def main() -> None:
    import torch
    from datasets import load_dataset
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[step 1/5] loading model + tokenizer ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    device = torch.device("cpu")
    model.to(device)

    # Pythia (GPTNeoX) uses rotary embeddings applied inside attention, NOT an
    # additive positional embedding on the residual stream. That means the
    # layer-0 residual stream is literally just the token embedding W_E[t].
    # This is itself informative for our question: if there is no additive
    # positional signal at layer 0, then any BOS-vs-not classification from
    # layer-0 residuals must come from token identity (BOS token vs others).
    # We still run the three conditions and report, noting this architectural
    # fact in findings.
    embed_layer = model.get_input_embeddings()  # nn.Embedding W_E
    hidden_size = embed_layer.embedding_dim
    print(f"  hidden_size = {hidden_size}")
    print(f"  model uses rotary pos emb (no additive pos emb on residual)")

    print("[step 2/5] loading WikiText-103 sample...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=False)
    # filter very short lines
    texts: list[str] = []
    for row in ds:
        t = row["text"].strip()
        if len(t) > 200:
            texts.append(t)
        if len(texts) >= N_SEQUENCES * 3:
            break
    rng = random.Random(SEED)
    rng.shuffle(texts)
    texts = texts[:N_SEQUENCES]
    print(f"  collected {len(texts)} sequences")

    print("[step 3/5] extracting representations at BOS and non-BOS positions...")
    # We'll collect three feature matrices, each of shape (2*N, hidden):
    #   first N rows: BOS position, label 1
    #   next  N rows: non-BOS position, label 0
    full_resid = []
    tok_emb_only = []
    pos_info_only = []

    # For the "positional information only" representation: zero out token
    # embeddings and run inputs_embeds through layer 0 to capture whatever
    # positional / architectural signal exists at position 0 vs position 50.
    # We tap the output of layer 0 (first transformer block) so that rotary /
    # positional effects applied inside attention are reflected.
    # We register a hook on layer 0.

    captured: dict[str, torch.Tensor] = {}

    # Find first transformer block
    # Pythia path: model.gpt_neox.layers[0]
    try:
        first_block = model.gpt_neox.layers[0]
    except AttributeError:
        raise RuntimeError("Expected Pythia/GPTNeoX architecture with .gpt_neox.layers")

    def make_hook(key: str):
        def hook(_mod, _inp, out):
            # GPTNeoX layer output is a tuple; first element is hidden states
            h = out[0] if isinstance(out, tuple) else out
            captured[key] = h.detach().clone()
        return hook

    handle = first_block.register_forward_hook(make_hook("layer0_out"))

    try:
        for i, text in enumerate(texts):
            if (i + 1) % 25 == 0:
                print(f"  seq {i+1}/{len(texts)}")
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
            )
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] <= NON_BOS_POS:
                continue
            attn = torch.ones_like(input_ids)

            # (a) Full residual at layer-0 OUTPUT (i.e. after block 0),
            # but we actually also want the pre-block residual to match the
            # plan's "layer-0 residual". We'll grab both: the hooked layer0_out
            # is post-block-0; the token embedding is the pre-block residual.
            # For consistency, define "full residual" as post-block-0 hidden
            # state, since that is the first point where positional info has
            # been injected via rotary attention.
            with torch.no_grad():
                _ = model(input_ids=input_ids, attention_mask=attn)
            h_full = captured["layer0_out"][0]  # (seq, hidden)

            # (b) Token embedding only: W_E[token_id] at the two positions
            with torch.no_grad():
                h_tok = embed_layer(input_ids)[0]  # (seq, hidden)

            # (c) Positional info only: zero token embeddings, run through
            # layer 0, read hidden state. Any difference between pos 0 and
            # pos 50 here is purely positional/architectural.
            zero_embeds = torch.zeros_like(h_tok).unsqueeze(0)  # (1, seq, hidden)
            with torch.no_grad():
                _ = model(inputs_embeds=zero_embeds, attention_mask=attn)
            h_pos = captured["layer0_out"][0]

            full_resid.append(h_full[0].numpy())
            full_resid.append(h_full[NON_BOS_POS].numpy())
            tok_emb_only.append(h_tok[0].numpy())
            tok_emb_only.append(h_tok[NON_BOS_POS].numpy())
            pos_info_only.append(h_pos[0].numpy())
            pos_info_only.append(h_pos[NON_BOS_POS].numpy())
    finally:
        handle.remove()

    X_full = np.asarray(full_resid, dtype=np.float32)
    X_tok = np.asarray(tok_emb_only, dtype=np.float32)
    X_pos = np.asarray(pos_info_only, dtype=np.float32)
    # Labels: alternating 1, 0, 1, 0, ...
    n_pairs = X_full.shape[0] // 2
    y = np.tile(np.array([1, 0], dtype=np.int64), n_pairs)
    assert y.shape[0] == X_full.shape[0]
    print(f"  feature matrix shape: {X_full.shape}, labels: {y.shape}")

    print("[step 4/5] training 5-fold CV logistic regression probes...")

    def probe_acc(X: np.ndarray) -> tuple[float, float]:
        clf = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
        )
        scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy", n_jobs=1)
        return float(scores.mean()), float(scores.std())

    full_mean, full_std = probe_acc(X_full)
    print(f"  full layer-0 residual: {full_mean:.4f} ± {full_std:.4f}")
    tok_mean, tok_std = probe_acc(X_tok)
    print(f"  token-embedding only : {tok_mean:.4f} ± {tok_std:.4f}")
    pos_mean, pos_std = probe_acc(X_pos)
    print(f"  positional-info only : {pos_mean:.4f} ± {pos_std:.4f}")

    delta_full_vs_pos = full_mean - pos_mean
    delta_full_vs_tok = full_mean - tok_mean

    results = {
        "model": MODEL_NAME,
        "n_sequences": int(n_pairs),
        "non_bos_position": NON_BOS_POS,
        "max_length": MAX_LENGTH,
        "seed": SEED,
        "architectural_note": (
            "Pythia/GPTNeoX uses rotary positional embeddings applied inside "
            "attention, not an additive positional embedding on the residual. "
            "So the pre-block-0 residual is literally W_E[token_id]. We tap "
            "the post-block-0 hidden state as 'layer-0 residual' to include "
            "the first point at which positional information can affect the "
            "stream (via rotary in attention)."
        ),
        "probes": {
            "full_residual_post_block0": {"mean_acc": full_mean, "std_acc": full_std},
            "token_embedding_only": {"mean_acc": tok_mean, "std_acc": tok_std},
            "positional_info_only": {"mean_acc": pos_mean, "std_acc": pos_std},
        },
        "deltas": {
            "full_minus_pos_only": delta_full_vs_pos,
            "full_minus_tok_only": delta_full_vs_tok,
        },
        "interpretation_rule": (
            "If full_minus_pos_only is small (<~0.05), the layer-0 BOS signal "
            "is largely explained by positional/architectural information. "
            "If full_minus_tok_only is small, it's largely explained by "
            "token identity. Both can be large (non-exclusive)."
        ),
    }

    results_path = OUT_DIR / "results.json"
    with results_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"  wrote {results_path}")

    print("[step 5/5] plotting...")
    labels = ["full residual\n(post-block-0)", "token emb\nonly", "positional\ninfo only"]
    means = [full_mean, tok_mean, pos_mean]
    stds = [full_std, tok_std, pos_std]
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.arange(len(labels))
    ax.bar(xs, means, yerr=stds, capsize=5, color=["#4c72b0", "#dd8452", "#55a868"])
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("5-fold CV accuracy (BOS vs pos-50)")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("What drives layer-0 BOS probe accuracy?")
    ax.legend(loc="lower right")
    for x, m in zip(xs, means):
        ax.text(x, m + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    plot_path = OUT_DIR / "plot.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"  wrote {plot_path}")

    print("done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)