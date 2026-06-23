# Replicating Bengio et al. (2003), "A Neural Probabilistic Language Model"

Notes on the changes made to [impl.ipynb](impl.ipynb) to bring the MLP language model
in line with the original paper (JMLR 3:1137–1155). Quotes and numbers below are taken
from the paper itself (extracted to `paper_text.txt`).

The goal: reproduce the paper's central result — a neural LM that beats a smoothed
n-gram baseline on the Brown corpus. The paper reports the best neural model at test
perplexity **252** vs the best n-gram at **312** (~24% better), and the deleted-
interpolation trigram at **336** (~33% worse than the net).

---

## 0. Initialization (the revert, handled carefully)

**What the paper did.** It does not give a formula, but states the weights were set by
*random* initialization: *"Random initialization of the word features was done (similarly
to initialization of neural network weights)."* The paper trains with stochastic gradient
and cites LeCun et al.'s *"Efficient BackProp"* (1998), whose standard recipe is **small
random weights scaled by `1/√fan_in`** (mean 0). So "random init" in 2003 meant *small,
fan-in-scaled* values — **not** a unit-variance Gaussian.

**Decision.** The earlier fix used `(5/3)/√fan_in` — the `5/3` is the *tanh gain* from
Glorot & Bengio (2010), which postdates the paper. That specific factor is removed.
But I **kept the `1/√fan_in` scaling**, because:

- It is period-faithful (LeCun 1998, which the paper cites).
- Reverting all the way to plain `torch.randn` (std 1) is *not* what the paper did and
  would reproduce the tanh-saturation failure (pre-activation std ≈ 16 → dead hidden
  layer → dev ppl ~330). The paper's model was not broken in that way.

```python
W1 = torch.randn((fan_in, 300), generator=g) / fan_in**0.5   # was: * (5/3) / fan_in**0.5
b1 = torch.zeros(300)                                         # biases init to 0 (standard)
```

If you want the *literal* `randn` revert, it's a one-line change — but expect the
saturation regression. I judged faithfulness to the paper's *result* (a model that
trains) over faithfulness to a `torch.randn` call the paper never made.

---

## 1. Smooth decreasing learning rate + weight decay + longer training

**What the paper did.**

- Optimizer: *"Stochastic gradient ascent"* on the log-likelihood — i.e. plain SGD
  (no momentum, no Adam; Adam did not exist until 2014).
- Learning-rate schedule: *"the initial learning rate was set to ε₀ = 10⁻³ ... and
  gradually decreased according to the following schedule: ε_t = ε₀ / (1 + r·t)"*,
  with `t` = number of parameter updates and `r = 10⁻⁸`. Note this is a **very gentle**
  decay (over ~16M per-example updates the rate drops only ~15%).
- Weight decay: *"a weight decay penalty applied only to the weights of the neural
  network and to the C matrix, not to the biases."* Value: **10⁻⁴ on Brown**.
- Training length: *"Apparent convergence ... was obtained after around 10 to 20 epochs
  for the Brown corpus"*, with early stopping on the validation set.

**What I implemented** (cell 18):

```python
eps0, r, wd = 0.1, 1e-4, 1e-4
lr = eps0 / (1 + r * t)                       # paper's schedule shape
for p in weights: p.data += -lr * (p.grad + wd * p.data)   # decay on weights + C
for p in biases:  p.data += -lr * p.grad                   # not on biases
```

**The one concession — batch size.** The paper's ε₀=10⁻³, r=10⁻⁸ are for *per-example*
SGD (one update per word, ~800k updates/epoch). This notebook uses minibatches of 4096
(~238 updates/epoch), so:

- ε₀=10⁻³ per *batch* would be ~3400× too slow → scaled up to **0.1** (the value that
  already worked for us).
- `r` retuned to **10⁻⁴** so the rate decays gently over the run (≈2× over 40 epochs),
  matching the *shape* of the paper's schedule rather than its raw constant.

This is the only place the implementation knowingly departs from the paper, and it is
forced by the minibatch choice, not by preference. `num_epochs = 40` (the paper's 10–20
was per-example; minibatching needs more passes).

---

## 2. Direct (skip) connections from word features to output

**What the paper did.** The output layer is:

> `y = b + W·x + U·tanh(d + H·x)`

where `x` is the concatenation of the context word feature vectors, `U·tanh(d + H·x)` is
the hidden-layer path, and **`W·x` is the direct (linear) connection** from the input
features straight to the output — *"W is optionally zero (no direct connections)."* The
paper found these connections give *"a bit more capacity and faster learning of the
'linear' part of the mapping"* (convergence in ~10 epochs with them vs ~20 without).

The original notebook only had the `U·tanh(...)` path. I added the `W·x` term.

**What I implemented:**

```python
Wd = torch.randn((fan_in, len(vocab)), generator=g) * 0.01   # W : direct connections
...
logits = x @ Wd + h @ W2 + b2                                # y = b + Wx + U tanh(d + Hx)
```

`Wd` was added to the parameter list and to every forward pass (training, the three
loss-eval cells, full-dev loss, the mixture cell, and sampling).

---

## 3. Neural + trigram mixture (interpolation)

**What the paper did.** This is the piece most people miss, and it drove the headline
result: *"mixing the output probabilities of the neural network with the interpolated
trigram always helps to reduce perplexity ... the neural network and the trigram make
errors ... in very different ways."* The mixture uses **weight 0.5 on each**
(Table 1 caption). The best entry in Table 1 (test ppl **252**) is a neural+trigram mix.

**What I implemented** (new cell after the trigram cell): for every dev event, take the
MLP's probability and the interpolated trigram's probability of the true next word, mix
them `0.5/0.5`, and report perplexity for MLP-alone, trigram-alone, and the mixture. A
sanity `assert` confirms the trigram stream and the MLP's `Ydev` are the same events in
the same order before mixing.

```python
mix_p = 0.5 * mlp_p + 0.5 * tri_p
```

Even if the standalone MLP only ties the trigram, the mixture should beat both — exactly
as in the paper.

---

## Remaining deviations from the paper (not yet addressed)

These are honest differences between this notebook and the paper's Brown setup. None were
in scope for the three requested changes, but they affect absolute perplexity:

| Aspect | Paper (Brown) | This notebook |
|---|---|---|
| Vocabulary | 16,383 (rare words freq ≤3 merged) | 10,000 (+ `<unk>/<s>/</s>`) |
| Word features `m` | 30 | 50 |
| Hidden units `h` | up to 100 | 300 |
| Context `n−1` | 4 words (best: n=5) | 5 words |
| n-gram baseline | Modified Kneser-Ney / class-based | fixed-λ linear interpolation |
| SGD granularity | per-example | minibatch (4096) |
| Train/valid/test | 800k / 200k / 181k words | 80/10/10 split of Brown sentences |

The differing vocabulary and the much simpler (weaker) trigram baseline mean our absolute
perplexities won't match the paper's table — but the *qualitative* result (neural ≈/> the
trigram, mixture clearly best) is what we're reproducing.

---

## Progress so far (dev perplexity)

| stage | full dev ppl |
|---|---|
| original (std-1 init, step-decay SGD, no skip/mix) | 330 |
| + fan-in init fix | 258 |
| + 50 epochs | 226 |
| trigram baseline | 212 |
| paper-faithful MLP (skip + weight decay + ε₀/(1+rt), 40 ep) | 226 |
| **0.5·MLP + 0.5·trigram mixture** | **160** |

The standalone MLP (226) still sits just above the trigram (212) — unsurprising given our
weaker 10k-vocab setup and simpler baseline. But the **mixture (160) beats the trigram by
~24.6%**, matching the paper's headline ~24% Brown improvement and confirming its core
claim: the neural model and the n-gram make different errors, so combining them wins.
The skip connections roughly doubled the parameter count (3.6M → 6.1M) without moving the
standalone number much — consistent with the paper's note that they mainly speed up
learning of the linear part rather than improve generalization.
