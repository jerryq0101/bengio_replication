# bengio_impl

A from-scratch replication of **Bengio et al. (2003), "A Neural Probabilistic Language
Model"** (the paper from Karpathy's makemore lecture 3), trained on the NLTK Brown corpus.
Goal: reproduce the paper's central result — a neural LM that, mixed with an n-gram, beats
a smoothed trigram baseline.

All the work lives in [impl.ipynb](impl.ipynb). Design decisions and paper citations are in
[REPLICATION_NOTES.md](REPLICATION_NOTES.md); the paper text used for quotes is in `paper_text.txt`.

## Results (dev perplexity)

| model | dev ppl |
|---|---|
| MLP (paper-faithful) | ~226 |
| trigram baseline | 212 |
| **0.5·MLP + 0.5·trigram mixture** | **~160** |

The mixture beats the trigram by ~24%, matching the paper's headline Brown result. The
standalone MLP doesn't beat the trigram in this 10k-vocab setup — the win comes from the
mixture, exactly as the paper reports.

## Model

`y = b + W·x + U·tanh(d + H·x)` (with direct/skip connections `W·x`)

- Brown corpus, 80/10/10 sentence split; vocab 10,000 (+ `<unk>`, `<s>`, `</s>`)
- context = 5 previous words, 50-dim embeddings, 300 tanh hidden units (~6.1M params)
- SGD with the paper's schedule `eps_t = eps0/(1+r·t)` (eps0=0.1, r=1e-4, batch-size-rescaled
  from the paper's per-example 1e-3/1e-8), weight decay 1e-4 on weights + `C` (not biases),
  40 epochs, batch size 4096
- init: `1/sqrt(fan_in)` (LeCun 1998), no plain `randn` (would saturate tanh)

## Setup & run

Uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # create .venv and install deps (torch, nltk, jupyter, matplotlib)
```

Then either:

- **VSCode**: open `impl.ipynb`, Select Kernel → the uv `.venv`, Run All.
- **CLI**: `uv run jupyter nbconvert --to notebook --execute --inplace impl.ipynb`

To rerun training cleanly, execute the notebook top-to-bottom (params re-init before the
training loop). Brown is downloaded automatically on first run (CUDA used if available).
```
