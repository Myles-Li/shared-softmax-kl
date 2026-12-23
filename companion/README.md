# When does splitting a softmax help?

A language model already assigns one score to every token. Could it predict better by moving its output vector in two opposite directions and mixing the probabilities? In some contexts the answer is yes. Predicting the useful direction without seeing the answer is much harder.

[English paper, 20 pages](paper.pdf) · [LaTeX](paper.tex) · [Rebuild](BUILD.md) · [Lean proofs](Fork.lean) · [Verification scope](FORMAL.md) · [Reproduction](REPRODUCE.md) · [Results](results/summary.txt)

This is a self-contained companion to [Sharing or widening a softmax? v1.1](https://github.com/Myles-Li/shared-softmax-kl/tree/v1.1). The random-table results use explicit lemmas from that paper. [Yang et al.](https://arxiv.org/abs/1711.03953) introduced Mixture of Softmaxes and [Fukumizu et al.](https://papers.neurips.cc/paper_files/paper/2002/file/2d3acd3e240c61820625fff66a19938f-Paper.pdf) studied local component splitting. The question here is whether **any amplitude** can help at a fixed midpoint.

The v1.3 preprint retains the results, numbering and verification scope of [v1.2](https://github.com/Myles-Li/shared-softmax-kl/tree/v1.2/companion). The [historical Typst source](paper.typ) corresponds to that earlier PDF.

## A test for a real vocabulary

Let P be the original model, T the desired distribution and u a vector of token scores, possibly including an intercept. Multiply P by cosh(tu) and renormalize. This is an exact probability mixture of two softmaxes. Some amplitude reduces forward KL if and only if the mean of u² under T exceeds its mean under P. When the test passes, every sufficiently small positive amplitude helps. With student second moment one in each context, the same test works for a common amplitude over many contexts. The paper gives counterexamples for a moving midpoint and unnormalized pooling.

## What happened on real models

The experiment uses SmolLM2 135M and 360M with a 1.7B teacher and Qwen2.5 0.5B with a 1.5B teacher. A two-coordinate oracle saw the teacher at each test prefix. On 439, 463 and 460 of 600 documentation and source-code positions respectively it found a split that numerically beat a lower bound on every single predictor in the specified box. The bound concerns the span of current and mean logits only.

The learned split reduced teacher KL by 0.000382 nats relative to the corresponding affine predictor for SmolLM2 360M. The sign reversed on Qwen. The two large models did not reliably improve on actual next-token labels. For speculative sampling, simple temperature calibration accounted for most of the acceptance improvement. This agrees with the importance of the baseline in [Liu et al.](https://arxiv.org/abs/2611.33111). We would start with a calibrated single head.

### Try the correction without a teacher

[stream.py](stream.py) only requires PyTorch and a saved low-dimensional coefficient file. Example with unpadded SmolLM2 360M base-model logits, using the teacher-KL fit. Raw logits must precede temperature, masks and truncation. Use one instance per uninterrupted stream or fixed batch.

```python
from stream import PrefixHead

head = PrefixHead("results/mid-kd.json", "history2")
scores = head.update(prompt_ids, prompt_logits)
# prompt_ids has shape [batch, time]. prompt_logits has shape [batch, time, vocabulary].
next_scores = head.update(new_input_ids, new_logits)
head.reset()
```

Pass each input once. To branch or roll back, replay the accepted prefix after resetting. Full prompt logits are needed for this implementation. The returned scores still need a sampler or a softmax. The temperature-only correction works without history. These coefficients are experimental and sensitive to domain, tokenizer and base checkpoint. The supplied generator uses an equivalent batched implementation with KV caching.

## A separate result for random tables

For a sparse uniform target on independent Gaussian rows, the companion derives an additive small-error reduction below turnover. For two branches it gives a constrained energy formula at intermediate odd sizes and a finer positive-part normal law in a specified even-size regime. The latter explicitly uses quantitative bounds from the [Aronow–Lopatto preprint](https://arxiv.org/abs/2609.09103). The Gaussian predictor sees the target rows. Those assumptions do not describe the learned checkpoints.

## Verification and attribution

Run `python -B verify.py` with NumPy for a package check. Run `python -B stream.py` for the PyTorch adapter tests. See [REPRODUCE.md](REPRODUCE.md) before downloading inputs. [FORMAL.md](FORMAL.md) distinguishes Lean proofs from probabilistic arguments. [RIGHTS.md](RIGHTS.md) lists licensing boundaries. The research and drafting used OpenAI Codex. This is a research artifact with no claim of external review.
