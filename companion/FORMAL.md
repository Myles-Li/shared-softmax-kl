# Lean scope

[Fork.lean](Fork.lean) uses Lean 4.33.1 and the Mathlib revision in [lakefile.toml](lakefile.toml). It is self-contained apart from Mathlib. In a clean directory with the matching Lean toolchain and a working Lake install, use

```sh
lake update
lake exe cache get
lake env lean -j2 Fork.lean
```

Alternatively run the last command with the absolute path to Fork.lean from a project already pinned to the same revision. [axioms.txt](axioms.txt) records the requested axiom outputs. The file has 39 lemmas and theorems. The displayed declarations use only propext, Classical.choice and Quot.sound. The first command may create large local dependencies.

## Results

* `kl_split_iff` gives the equivalence in Theorem 1 for a finite type, positive probability P, nonnegative probability T and arbitrary real score u. The prediction is P times cosh(tu) divided by its sum. The KL definition uses Lean's total log with the zero-weight convention. `predict_mass` gives normalization and `kl_identity` gives the exact gain.
* `kl_pool_iff` proves Theorem 2 for finite contexts and tokens, nonnegative normalized context weights and the same pointwise distribution conditions. Every context has student second moment exactly one, even if its weight is zero. The conclusion uses the teacher second moment under the joint law on context and token.
* `rise`, `s_aux`, `t_aux`, `sr`, `tr`, `tangent`, `weighted_line`, `lower_mg` and `upper_score` prove the two supporting inequalities, including their calculus dependencies. `no_gain` treats all real amplitudes including zero and degenerate scores. `from_curvature`, `d_minor`, `d_slopeG`, `profitable` and `split_iff` establish small-step sufficiency and the equivalence for the gain function.
* `joint_mass`, `joint_energy`, `pool_eq` and `pool_iff` prove the joint-law reduction and pooled sign criterion. `pair_identity` and `gate_identity` are scalar identities used to connect the normalizer to the two softmaxes. `box_bound` assumes the first-order convex support inequality and derives the box error bound. `accepted_step` proves the likelihood-ratio identity for one accepted token.
* `pair_cost`, `window_shift`, `gram_pair`, `finite_coercive`, `absorb` and `no_lattice_escape` concern the positive-part identity, cancellation, two-group normalization, lower bound, absorption and strict positivity in Sections 12–21. `gauss_overlap` is only a scalar rearrangement assuming a comparison, not the Gaussian covariance integral.

* `radius_pair_exact`, `root_remainder`, `radius_slack`, `second_order_pair` and `odd_penalty` check the finite algebra for Theorem 10. The square-root polynomial remainder and budget-slack identities are exact. The asymptotic order of the remaining terms is proved on paper.

## Outside the formalization

The matrix and gate interpretations beyond those scalar identities, projection constraints, empirical fitting, numerical margins and software are not verified by Lean. The proofs of Theorem 3 through Theorem 10 rely on the paper. They involve Gaussian concentration and comparison, a triangular-array coupling, SK input, a marked limiting profile and asymptotic optimization. Full verification of these dependencies would require substantially more than three days. Only the listed finite parts of those arguments are formalized. In particular the external preprint bounds are neither declared as Lean axioms nor verified here.
