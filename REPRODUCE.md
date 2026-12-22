# Reproduction protocol

Use a clean extraction. Run from its root with assertions enabled. Write new results outside the package. Paths below assume sibling folders named `data` and `rerun`. Create a fresh output directory first.

```sh
python -B -c "from pathlib import Path; Path('../rerun').mkdir(exist_ok=False)"
python -B verify.py
python -B summary.py
```

The first check verifies the manifest, the saved tables and the Lean declaration list. The second recomputes the descriptive summaries, test splits and signs from the supplied rows. They do not train models or run Lean. Raw test rows use file −1 for pooled results, 0 through 5 for test files and blank for unselected configurations. The test data are interleaved documentation then source per module. The pooled calibration error uses pooled bins. It need not equal the average of the six file errors.

## CPU experiments

A tested CPU environment used Python 3.13, NumPy 2.3.2, SciPy 1.16.2 and requests. In a new environment install those packages, then run the desired checks. Only fetch.py uses the network. It validates all pinned SHA-256 digests in [inputs.txt](inputs.txt), including existing files. It needs roughly 200 MB of external input storage.

```sh
python -B spectrum.py > ../rerun/spectrum.txt
python -B window.py > ../rerun/window.txt
python -B gaussian.py ../rerun/gaussian.csv
python -B fetch.py ../data
python -B certify.py ../data > ../rerun/integer.txt
python -B controls.py ../data > ../rerun/controls.txt
```

Use UTF-8 redirection, for example PowerShell 7 or a POSIX shell. The grid script is self-contained given NumPy. Count vectors encode nonzero levels and include all k words in these examples. The solver takes sorted, positive descending levels of k times probability. Its two cap conventions are controlled by `total`. The error bar bounds the real grid approximation, excluding floating-point error.

[window.py](window.py) checks all ordered group counts for 2–5 branches and 1–15 words using rational arithmetic. It tests the spin representation, contrast identities and matching interpolation on all balanced partitions up to sign of four small Gaussian instances. It independently solves a rectangular least-squares problem and checks the assigned-branch loss bound against actual probabilities. The [last 15 rows](results/window.txt) give target-only diagnostics for Section 22. Each group score is computed using the Cholesky factor of a sampled Gram matrix as an equivalent representation of the target rows. The last column is the largest signed exponent divided by the square root of L. A negative sign is favorable. Scales 16, 64 and 256 were checked first, then 4096 was added after observing positive signs throughout. These trials do not generate an exponentially large vocabulary or certify a finite-size KL separation. Different numerical libraries may change rounding.

Gaussian rows are ordered by table, seed, target and column choice. The wide tangent lower estimate and feasible value refer to the same table across those choices. Columns joint and per are mixture upper estimates under the total and separate caps. Results vary with numerical libraries. No global mixture optimizer is assumed. The first twelve Gaussian tables and token seed 822074 are exploratory cases reused for verification. Later seeds and the independently drawn extra tables test sensitivity.

For the fixed table, `certify.py` derives the integer matrices from the pinned bytes. NumPy and SciPy propose candidates. The final assertions use exact arithmetic, with explicitly bounded narrow integer products before conversion to Python integers. The square inverse check uses row-sum norms. The ranking columns give the inverse residual E, the rounded-up weight correction and smallest pivot weight. The two bit columns give a rounded display of the single-branch entropy bound and the two-branch upper bound. Every integer decision precedes conversion to decimal. Candidate discovery may depend on BLAS, but a failed assertion is never a certificate. The controls script repeats fixed-mean failures and the 15 semantic pairs. The six labels 0–5 are letters, months, digits, colors, verbs and nouns.

## Teacher and training experiments

Use another environment with Python 3.12, NumPy 2.3.3, PyTorch 2.6.0, safetensors 0.8.0 and tokenizers 1.0.0. The original run used CUDA 11.8 builds on an RTX 4060 Laptop GPU with 8 GiB. The programs also select CPU when CUDA is absent. CPU runs can be much slower. Only run one GPU experiment at a time.

```sh
python -B models.py ../data
python -B oracle.py ../data ../rerun/refined.csv
python -B train.py ../data ../rerun/pilot.csv
python -B train.py ../data ../rerun/extended.csv --second
python -B summary.py ../rerun
```

All necessary code is local. We execute no Python from the data folder or the model repositories. The predictor sees only the student state. During training the targets come from teacher features at the same positions. Inputs use nonoverlapping 65-token blocks within each file, without prepending an extra token. The model consumes 64 tokens, predicting positions 2–65. Both tokenizers must produce the same token IDs. Generation of frozen body states uses binary64 and causal attention. Projected logits and fitting use binary32. The oracle reevaluates final directions in binary64 after normalizing the stored binary32 target. The effective matrix and offset were formed in binary32. Tangent results outside the integer experiment are numerical estimates.

The oracle files use the last 64 blocks, four positions per block, from statistics and csv documentation and source. The other blocks in that call are unused. The permuted target shuffles all rows using a common permutation. The original top-32 mass is repeated for all four variants. Cold columns use temperature 0.5. The shared budget is tested only on the natural target. Elsewhere total is missing. The summary pools the random and single-solution restarts, a duplicate of the single fit and, where feasible, the total-budget fit. Failed starts remain in the table. This oracle has access to the answer at fitting time.

The pilot and extended adaptation trials use two disjoint sets of test files, separate from the oracle files. Split details and totals appear in section 13. All selected heads are evaluated once per seed on the same held-out positions. Next-token accuracy, four-token greedy exact match and ten-bin confidence calibration are task diagnostics. No external teacher is consulted in the prediction path at evaluation. Reference teacher probabilities are needed only to score KL. Parameters, additional training peak memory, training-loop time, full-distribution latency, throughput and untruncated sampling latency are recorded separately. Speed tests use binary32 inference and synchronized GPU timing. The teacher and data-generation costs are not included in loop times. Do not treat measured timing as reproducible to the final decimal.

An optional cross-check against GPT-NeoX in transformers 4.46.3 uses a separate installation with tokenizers 0.20.3 and huggingface-hub 0.26.5. Run `python -B compare.py ../data`. It checks 128 positions per model on CPU, tolerating obsolete attention-mask and rotary buffers in the older checkpoint. On the reference run the maximum total variation was below 0.00000061 for each checkpoint.

## Lean and manuscript

Install Lean through elan. In a disposable copy with network access, use the pinned dependency. Alternatively run the last command from an existing Mathlib environment at this revision with the full source path.

```sh
lake update
lake exe cache get
lake env lean -j2 Shared.lean
```

Compare all 36 lines with [axioms.txt](axioms.txt) and read [formal scope](FORMAL.md). The recorded run used an existing Mathlib build and fresh source, without any compiled project artifacts.

Use the included SVG, or regenerate it with `python -B plot.py > uniform.svg` in a disposable copy. Install the Python typst package 0.15.2 (its compiler reports 0.15.1). This command sets a fixed PDF timestamp for repeatability.

```sh
python -B -c "import typst; typst.compile('paper.typ',output='../rerun/paper.pdf',timestamp=0)"
```

## Inputs and terms

The scripts fetch [Pythia-14m](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac) and [Pythia-70m](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) from EleutherAI. Both model cards list [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Inputs from [CPython v3.11.9](https://github.com/python/cpython/tree/v3.11.9) retain the [upstream terms](https://docs.python.org/3.11/license.html). This version predates many modern evaluations. Nothing here guarantees the models had never seen related material. The package includes neither weights nor token sequences. The data tables contain derived measurements only.

Dependency and font rights are separate. See [Mathlib](https://github.com/leanprover-community/mathlib4), [Libertinus](https://github.com/alerque/libertinus), [New Computer Modern](https://ctan.org/pkg/newcomputermodern) and [DejaVu](https://dejavu-fonts.github.io/License.html). The included PDF uses embedded font subsets. The article, figures and software have the distinct scopes described in [README](README.md).


## Timing sensitivity

[timing-replay.csv](results/timing-replay.csv) contains the selected-run timing and incremental memory fields from a second clean run of the learning scripts. The extended wide adapter at seed 60 had a 29.04 ms full-prefill median in the repeat versus 6.68 ms originally. The cause is unresolved. This is an additional reason to avoid a speed conclusion. Across both training rounds all validation and test quality fields matched the first runs, including the losing configurations on validation.
