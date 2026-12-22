# Replication

Run from an extracted copy with Python assertions enabled. Keep the original tables unchanged. The package includes every file needed for the mathematical checks except the listed software and libraries. The GPU experiments require separate checkpoint and corpus downloads.

## Lightweight checks

With Python 3.12 or 3.13 and NumPy 2.3.2 or 2.3.3 run

```sh
python -B verify.py
```

The verifier checks the file manifest and local links. It recomputes summary tables, the two rational counterexamples, the finite random grid and the high-precision rounding check in a temporary directory. It checks saved numerical margins and the Lean receipt. It cannot verify random limits or authenticate a third-party copy. To exercise the unpadded streaming adapter with PyTorch, run `python -B stream.py` on CPU.

See [FORMAL.md](FORMAL.md) for Lean. To rebuild the English PDF using the Python binding typst 0.15.2, with its bundled fonts, use

```sh
python -B -c "import typst; typst.compile('paper.typ', output='../rebuilt.pdf', timestamp=0)"
```

The PDF reports compiler version 0.15.1. Rendering can depend on fonts. There is no author field. The source links to the specific earlier paper and mathematical inputs.

## Large experiment

The tested environment used Python 3.12.9, PyTorch 2.14.1+cu130, NumPy 2.3.3, safetensors 0.6.2, packaging 25.0, tokenizers 0.21.4 and requests 2.32.5. Install PyTorch suited to your CUDA system separately. Transformers 4.53.3 is optional for the reference check. Use an isolated environment. Allow about 12 GB of working disk in addition to the software, 16 GB or more of host RAM and an otherwise idle BF16-capable GPU with roughly 8 GB of VRAM. Work is sequential. The scripts specify CUDA. No training service or API key is needed.

Use a dedicated scratch directory for the downloads and all intermediate tensors. Input digests are in [inputs.txt](inputs.txt). Only run with locally produced intermediate tensors. The first command downloads about 8.5 GB if missing, including five safetensors checkpoints. It verifies each SHA-256 before use, checks a pinned Python release and checks both the Gutenberg archive and the files read from it. An upstream archive update can break the hash check. Recover the exact archived version before proceeding. No custom checkpoint code runs.

```sh
python -B fetch.py ../scratch
python -B reproduce.py ../scratch ../rerun --reference
python -B rounding.py ../rerun
python -B independent.py ../scratch ../rerun
```

The rerun directory must be new. `reproduce.py` checks the inputs, extracts hidden states and validates all five decoders with the optional flag. It builds fit samples, fits the corrections, scores held-out data, runs more controls and the oracle, and checks the finite random grid. It then samples the large models and times the teacher-free generator. To skip generation, timings and their combined digest use `--no-timings`. This mode suffices to repeat the 53 files from the core sweep. Replication on the original machine matched those files byte for byte. File timing, floating-point reductions and checkpoint selection can vary on other machines. The sampled trajectories and clocks were measured once with the documented within-run repeats. The independent script recomputes 36 box margins from both normalized branches using NumPy float64 after BF16 vocabulary projection. The maximum absolute difference in the reported run was below 1.1e-9. The standalone rounding script is CPU-only.

To repeat only the paired trajectory and timing step after the core run, run

```sh
python -B rollout.py ../scratch ../rerun smol mid qwen
python -B summary.py ../rerun
```

After validation only the results directory is needed. Intermediate .pt files, models, source texts and archives remain in the chosen scratch folder. Retain them if needed for additional runs. Never delete a shared input directory.

## Reading the records

* `smol`, `mid` and `qwen` denote 135M to 1.7B, 360M to 1.7B and 0.5B to 1.5B, respectively. `smol-large` and `qwen-large` are label fits of the large models. The extra label-only screens `small-large` and `half-large` refer to the 135M and 0.5B checkpoints. The suffix here selects the second entry of a self-pair. No teacher scores enter the label fits.
* `kd` fits forward KL. `tv` fits total variation. `label` fits negative log likelihood. For label runs the KL and TV fields measure displacement from the original model. `in` pools documentation and Python source. The held-out split has 40 files, with paired modules across documentation and code. Books are a separate shift test. The actual CPython fitting file for the itertools documentation slot is weakref.py. The saved alias itertools.py is only a cache key. See [corpus.py](corpus.py) for every URL and split.
* `*-dev.csv` records selected checkpoints and counts. The epoch field is an optimizer step. The scalar and small matrix fits are in JSON. Learned embedding-sized vectors are retrained by the script. A null coefficient field denotes a fit stored only in scratch space. Label-only moment files have headers and no rows. `*-scores.csv` stores file-level metrics and contributions to ten calibration bins. [metrics.csv](results/metrics.csv) and [paired.csv](results/paired.csv) are aggregates and file-level percentile bootstrap intervals using 5,000 draws with seed 8331. These do not account for all dependence or search.
* `history2` is the learned split. `history` is its single-branch control. `temp2` only uses the current score as the split coordinate. `compact` and `linear` use constant context coefficients. `negative` changes the sign of the log-cosh term. `cache`, `cache2`, `flex`, `bias`, `bias2` and `rank4` add observed log counts, with nonlinear, bias or low-rank options. `temp_mem` adds squared features. The 14-coefficient affine control and learned diagonal on log probabilities are in `*-controls.csv`. The common 24-hidden-unit network is in `*-context.csv` with one record per seed and file. Its output layer always allocates five scalars, with some left unused by simpler methods. Each fit gets the same 80 steps, 384 prefixes per step and AdamW learning rate 0.002.
* `*-moment.csv` contains test feature moments at the history fit. The spectral JSON order is two eigenvalues, two eigenvector entries, amplitude, fitting gain, validation gain and whitening error. `*-ceiling.csv` gives the full teacher diagnostic at every twelfth index. The field certified_margin denotes the numerical value of the analytic lower-bound formula, subject to floating-point error. The limited column is the gain of the step-capped rule with the training-selected index over [0, .003, .01, .03, .08, .16, .32, .64]. Positive gains favor the split. The ceiling name refers to the information available, not an upper bound on all mixtures.
* `*-generated.csv` holds 58 prompt averages per method on sampled target-model continuations. No text is stored. The overlap and four-proposal estimate use all tokens including the tail. The latter is a conditional estimate, not measured verifier throughput. `*-time.csv` uses a warm-up and five rotating orders with CUDA synchronization. Step times average 80 runs of the vocabulary projection, correction and full sampling. They omit the decoder and incremental count update. Full timings include prefill, cache maintenance and 24 sampled tokens. There is large run-to-run noise, especially on the 360M and 0.5B drafts.
* [window.csv](results/window.csv) checks a finite signed-cost approximation using a GOE and counts within three of zero sign imbalance. Its input shift 0.54 is illustrative. It does not simulate the exponentially large outside table. [rounding.csv](results/rounding.csv) checks the joint-budget coefficient at five caps using 62-digit arithmetic. The local search has no claim to global optimality. The slow case near turnover is preserved.

The final discussion in the paper explains the remaining probability assumptions, numerical limits and reasons to avoid a deployment claim.
