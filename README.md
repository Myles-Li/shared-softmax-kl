# Sharing or widening a softmax?

A language model has to spread probability over many possible next words. Should it store a wider table of word vectors, or use the same table twice and mix the two predictions?

[Main paper](paper.pdf) · [LaTeX](paper.tex) · [Rebuild](BUILD.md) · [Companion paper](companion/paper.pdf) · [LaTeX](companion/paper.tex) · [Rebuild](companion/BUILD.md)

**Version 1.3** gives both papers a consistent JMLR preprint layout and searchable LaTeX sources. The statements, proofs, result numbers, data and Lean coverage are unchanged. The [previous edition](https://github.com/Myles-Li/shared-softmax-kl/tree/v1.2) retains both earlier PDFs.

**Companion study · [When does splitting a softmax help?](companion/paper.pdf)**

At a fixed midpoint, a proposed split can improve forward KL exactly when its squared scores average higher under the target than under the current model. We prove the criterion for arbitrary finite tables and a normalized version for multiple contexts. We also refine the random-table transition, including separate rounding scales for per-branch and shared budgets. The fine normal law uses the quantitative spin-glass input stated in Section 14 of the companion.

Can a model predict the useful split on its own? Across five SmolLM2 and Qwen2.5 checkpoints, including 1.5B and 1.7B models, a split that can see the teacher often helps inside a two-coordinate comparison. Once trained and evaluated without that information, the split failed to beat strong single-head controls consistently. Simple temperature calibration captured most of the observed acceptance improvement.

[Companion and results](companion/README.md) · [39 Lean declarations](companion/FORMAL.md) · [Streaming PyTorch adapter](companion/stream.py) · [Replication](companion/REPRODUCE.md) · [Rights and attribution](companion/RIGHTS.md)

## Original paper and experiments

Even in a simple random model, changing **only how the probability is divided among the same words** can change the answer. Near a critical width, choosing the groups after seeing the word vectors can even make the shared head's prediction error vanish while the wide head's error grows.

[Paper, 21 pages](paper.pdf) · [LaTeX source](paper.tex) · [Lean proof scope](FORMAL.md) · [Replication](REPRODUCE.md) · [Experimental results](results/summary.txt)

We study the smallest forward Kullback–Leibler divergence (KL) from the target distribution to a prediction. Smaller is better. [Yang et al.](https://arxiv.org/abs/1711.03953) introduced Mixture of Softmaxes. [Basri and Jacobs](https://proceedings.iclr.cc/paper_files/paper/2026/file/d9b42c5f263a3f7486e50b84d6bbc0d3-Paper-Conference.pdf) study relative probabilities and outside mass. Classical Gaussian geometry already explains much of the unbounded threshold. Our question is how small the loss can be under **finite query norms**, even with unrestricted adaptive choices of queries and mixture weights.

## Results and assumptions

The vocabulary table has independent standard Gaussian entries. The target uses a set of words chosen independently of that table. The set size and the vocabulary-to-set ratio both grow, with fixed branch count. Queries can be chosen separately for each target. No mask or free word-specific bias is supplied.

* **Theorems 1–2.** A uniform target has a closed first-order loss curve. For arbitrary probabilities on the same support, one high-probability event reduces all optimal losses to a deterministic allocation problem. The construction corrects exceptional outside logits without changing any target logit.
* **Theorem 5.** At the one-branch transition, the unscaled loss can approach ln 2 even when the normalized loss vanishes.
* **Corollaries 6–7.** Under a common squared-norm budget either sharing or widening can win. With a separate radius per branch, sharing matches widening to first order for a uniform target. The [allocation solver](spectrum.py) enumerates splits within equal-weight levels with a real-arithmetic grid error bound.
* **Sections 17–22.** A sharper approximation needs only the inner products among target rows. At the next scale the optimal shift is governed by a known balanced Potts spin glass constant. Theorem 10 connects that constant to optimized KL. Proposition 11 and Corollary 12 show how an odd word left over can change the answer. [Two-branch code](window.py) gives a polynomial-time sufficient construction, checks finite identities and retains unfavorable cases.

The critical example in Section 17 uses **separate** caps. The advantage is not asserted under the same total budget there. The integer and learning studies below use different, explicit comparisons.

## Do the gains survive on a real model?

[Integer checks](certify.py) establish strict separation from every unrestricted single query on eight specified synthetic supports of one fixed Pythia-14m table. [Teacher fits](oracle.py) test actual Pythia-70m distributions. Permuting words while keeping their probabilities can change the optimal-fit estimates sharply. The independent Gaussian assumptions do not describe a learned table.

When the student must produce its own queries, the [short adaptation trials](train.py) give no reason to recommend replacing the output layer. In the extended trial the two-pass equal mixture averaged **4.2644** held-out nats per token, versus **4.2593** for a maximum-logit head matched in parameters and projection arithmetic, and **4.2261** for adapting the existing vocabulary table with more trainable coefficients. Timing varied substantially on replay.

## Quick checks

For the companion run `python -B companion/verify.py` with NumPy. The streaming adapter test `python -B companion/stream.py` requires PyTorch. The companion has its own manifest and pinned [Lean entry point](companion/Fork.lean).

### Original study

Run from the repository root with Python 3.12 or 3.13. The first two commands use the standard library. The other two require NumPy.

```sh
python -B verify.py
python -B summary.py
python -B spectrum.py
python -B window.py
```

For example, `solve([4,28], [2,6/7], .1)` in [spectrum.py](spectrum.py) takes multiplicities and levels of k times the target probabilities. With the default total budget it returns about 0.85354 for sharing, 0.88571 for widening, a mesh allowance of 0.000934 for each and one best grid solution. These are leading-loss program values. Finite tables can differ.

The paper contains the probabilistic proofs. [Lean](Shared.lean) checks 36 finite declarations under [explicit assumptions](FORMAL.md). The manifest check compares the saved receipt. To actually run Lean and reproduce the experiments, follow the [protocol](REPRODUCE.md). The research was AI-assisted and has not undergone external peer review.

## Reuse and attribution

Version 1.3 typesets the original v1.1 study and the v1.2 companion. The two paper.typ files are archival sources for the earlier PDFs. See the [companion terms](companion/RIGHTS.md) for the new material. Suggested credit for the original paper is *Sharing or widening a softmax? Forward KL under Gaussian output budgets*, Shared Softmax contributors, version 1.3 (original results v1.1), [original repository](https://github.com/Myles-Li/shared-softmax-kl). Identify modifications and preserve existing notices.

* Original Python and Lean sources, configuration and command examples are under the [MIT license](LICENSE). Preserve the notice and permission text. The PDF build and check helpers and the underlying blank skeleton carry their [own MIT notice](STYLE-LICENSE). The [pinned official style](BUILD.md) is obtained separately under its upstream terms.
* The original article and figures, LaTeX and historical Typst manuscripts, SVG and LaTeX graphics, Markdown prose and original presentation of results are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* Raw numerical facts, hashes, diagnostics and external identifiers are records. No exclusive rights are asserted in them. External works and their metadata, model and tokenizer files, upstream code, data, dependencies and fonts retain their own terms. No third-party model, source document, training corpus or dependency is bundled. Embedded font subsets remain subject to their font licenses. See [input provenance](REPRODUCE.md#inputs-and-terms).
