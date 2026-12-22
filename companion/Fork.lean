import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

noncomputable section
namespace SharedFollowup
open Finset Real Set Filter Topology

lemma rise (f d : ℝ → ℝ) {a b : ℝ} (ab : a ≤ b)
    (df : ∀ x ∈ Icc a b, HasDerivAt f (d x) x)
    (pos : ∀ x ∈ Ioo a b, 0 ≤ d x) : f a ≤ f b := by
  rcases ab.eq_or_lt with h | h
  · rw [h]
  obtain ⟨c,hc,he⟩ := exists_hasDerivAt_eq_slope f d h
    (fun x hx => (df x hx).continuousAt.continuousWithinAt)
    (fun x hx => df x (Ioo_subset_Icc_self hx))
  have hs := pos c hc
  rw [he] at hs
  have h1 := (le_div_iff₀ (sub_pos.mpr h)).mp hs
  linarith

lemma s_aux {x : ℝ} (hx : 0 ≤ x) : sinh x ≤ x * cosh x := by
  have H := rise (fun y => y * cosh y - sinh y) (fun y => y * sinh y) hx
    (fun y _ => by
      convert ((hasDerivAt_id' y).fun_mul (Real.hasDerivAt_cosh y)).sub
        (Real.hasDerivAt_sinh y) using 1 <;> try rfl
      ring)
    (fun y hy => mul_nonneg hy.1.le (sinh_nonneg_iff.mpr hy.1.le))
  simp at H
  linarith

lemma t_aux {x : ℝ} (hx : 0 ≤ x) : x ≤ sinh x * cosh x := by
  have H := rise (fun y => sinh y * cosh y - y) (fun y => 2 * sinh y ^ 2) hx
    (fun y _ => by
      convert ((Real.hasDerivAt_sinh y).fun_mul (Real.hasDerivAt_cosh y)).sub
        (hasDerivAt_id' y) using 1 <;> try rfl
      nlinarith [cosh_sq_sub_sinh_sq y])
    (fun y _ => by positivity)
  simp at H
  linarith

theorem sr {a b : ℝ} (ha : 0 < a) (ab : a ≤ b) :
    sinh a / a ≤ sinh b / b := by
  apply rise (fun y => sinh y / y) (fun y => (cosh y * y - sinh y * 1) / y^2) ab
  · exact fun y hy => (Real.hasDerivAt_sinh y).fun_div (hasDerivAt_id' y) (ha.trans_le hy.1).ne'
  · intro y hy
    exact div_nonneg (by nlinarith [s_aux (ha.trans hy.1).le]) (sq_nonneg _)

theorem tr {a b : ℝ} (ha : 0 < a) (ab : a ≤ b) :
    -(sinh a / cosh a) / a ≤ -(sinh b / cosh b) / b := by
  apply rise (fun y => -(sinh y / cosh y) / y)
    (fun y => ((-(1 / cosh y ^ 2)) * y - -(sinh y / cosh y) * 1) / y ^ 2) ab
  · intro y hy
    have dr := (Real.hasDerivAt_sinh y).fun_div (Real.hasDerivAt_cosh y) (cosh_pos y).ne'
    have e : cosh y * cosh y - sinh y * sinh y = 1 := by nlinarith [cosh_sq_sub_sinh_sq y]
    rw [e] at dr
    exact dr.neg.fun_div (hasDerivAt_id' y) (ha.trans_le hy.1).ne'
  · intro y hy
    apply div_nonneg _ (sq_nonneg _)
    have cp := cosh_pos y
    field_simp
    nlinarith [t_aux (ha.trans hy.1).le]

lemma tangent (f d : ℝ → ℝ) (df : ∀ y, HasDerivAt f (d y) y)
    (mono : ∀ {a b : ℝ}, 0 < a → a ≤ b → d a / a ≤ d b / b)
    {x : ℝ} (hx : 0 < x) (y : ℝ) (hy : 0 ≤ y) :
    f x + d x / x / 2 * (y^2 - x^2) ≤ f y := by
  let g := fun u => f u - d x / x / 2 * u^2
  let e := fun u => d u - d x / x * u
  have der (u : ℝ) : HasDerivAt g (e u) u := by
    unfold g e
    convert (df u).sub (((hasDerivAt_id' u).pow 2).const_mul (d x / x / 2)) using 1 <;> try rfl
    ring
  rcases le_total x y with h|h
  · have H := rise g e h (fun u _ => der u)
      (fun u hu => sub_nonneg.mpr ((le_div_iff₀ (hx.trans hu.1)).mp (mono hx hu.1.le)))
    unfold g at H
    linarith
  · have H := rise (fun u => -g u) (fun u => -e u) h (fun u _ => (der u).neg)
      (fun u hu => neg_nonneg.mpr (sub_nonpos.mpr
        ((div_le_iff₀ (hy.trans_lt hu.1)).mp (mono (hy.trans_lt hu.1) hu.2.le))))
    unfold g at H
    linarith

variable {I : Type} [Fintype I]

def energy (P u : I → ℝ) := ∑ i, P i * (u i)^2
def mg (P u : I → ℝ) (t : ℝ) := ∑ i, P i * cosh (t * u i)
def score (P u : I → ℝ) (t : ℝ) := ∑ i, P i * log (cosh (t * u i))
def gain (P T u : I → ℝ) (t : ℝ) := score T u t - log (mg P u t)

lemma weighted_line (P u : I → ℝ) (hp : ∑ i, P i = 1) (x b c t : ℝ) :
    ∑ i, P i * (b + c * ((t * u i)^2 - x^2)) =
      b + c * (t^2 * energy P u - x^2) := by
  simp only [energy, mul_sub, mul_add, mul_pow, sum_add_distrib, sum_sub_distrib]
  simp_rw [← mul_assoc]
  simp only [← sum_mul, hp, one_mul, mul_sum]
  congr 2
  apply sum_congr rfl
  intro i _
  ring

lemma lower_mg (P u : I → ℝ) (h : ∀ i, 0 ≤ P i) (hp : ∑ i, P i = 1)
    {x : ℝ} (hx : 0 < x) (t : ℝ) (he : x^2 = t^2 * energy P u) :
    cosh x ≤ mg P u t := by
  have hl := weighted_line P u hp x (cosh x) (sinh x / x / 2) t
  rw [he, sub_self, mul_zero, add_zero] at hl
  unfold mg
  conv_lhs => rw [← hl]
  apply sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (h i)
  have ht := tangent cosh sinh Real.hasDerivAt_cosh sr hx |t * u i| (abs_nonneg _)
  rw [sq_abs, cosh_abs, he] at ht
  exact ht

lemma upper_score (T u : I → ℝ) (h : ∀ i, 0 ≤ T i) (hp : ∑ i, T i = 1)
    {x : ℝ} (hx : 0 < x) (t : ℝ) (he : t^2 * energy T u ≤ x^2) :
    score T u t ≤ log (cosh x) := by
  let c := sinh x / cosh x / x / 2
  have hc : 0 ≤ c := div_nonneg (div_nonneg (div_nonneg
    (sinh_nonneg_iff.mpr hx.le) (cosh_pos x).le) hx.le) (by norm_num)
  have hl := weighted_line T u hp x (log (cosh x)) c t
  have hb := mul_nonpos_of_nonneg_of_nonpos hc (sub_nonpos.mpr he)
  have hder (y : ℝ) : HasDerivAt (fun w => -log (cosh w)) (-(sinh y / cosh y)) y :=
    ((Real.hasDerivAt_cosh y).log (cosh_pos y).ne').neg
  unfold score
  refine le_trans ?_ (hl.le.trans (add_le_of_nonpos_right hb))
  apply sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (h i)
  have ht := tangent (fun w => -log (cosh w)) (fun w => -(sinh w / cosh w))
    hder tr hx |t * u i| (abs_nonneg _)
  rw [sq_abs, cosh_abs] at ht
  unfold c
  rw [neg_div, neg_div] at ht
  linarith

lemma no_gain (P T u : I → ℝ)
    (h : ∀ i, 0 ≤ P i) (hp : ∑ i, P i = 1)
    (g : ∀ i, 0 ≤ T i) (ht : ∑ i, T i = 1)
    (he : energy T u ≤ energy P u) (t : ℝ) : gain P T u t ≤ 0 := by
  have hu : 0 ≤ energy T u := sum_nonneg fun i _ => mul_nonneg (g i) (sq_nonneg _)
  have hn := mul_nonneg (sq_nonneg t) (hu.trans he)
  rcases hn.eq_or_lt with hz | hz
  · have zz : ∀ (M : I → ℝ), (∀ i, 0 ≤ M i) → t^2 * energy M u ≤ 0 →
        ∀ i, M i = 0 ∨ t * u i = 0 := by
      intro M hm hh i
      have li := single_le_sum (s := Finset.univ) (f := fun j => M j * u j ^ 2)
        (fun j _ => mul_nonneg (hm j) (sq_nonneg _)) (mem_univ i)
      have qi : M i * (t * u i)^2 ≤ 0 := calc
        _ = t^2 * (M i * u i ^ 2) := by ring
        _ ≤ _ := (mul_le_mul_of_nonneg_left li (sq_nonneg t)).trans hh
      exact (mul_eq_zero.mp (le_antisymm qi (mul_nonneg (hm i) (sq_nonneg _)))).imp_right
        (fun hh => sq_eq_zero_iff.mp hh)
    have hs : score T u t = 0 := by
      apply sum_eq_zero
      intro i _
      rcases zz T g ((mul_le_mul_of_nonneg_left he (sq_nonneg t)).trans hz.ge) i with hi|hi <;> simp [hi]
    have mm : mg P u t = 1 := by
      refine Eq.trans ?_ hp
      apply sum_congr rfl
      intro i _
      rcases zz P h hz.ge i with hi|hi <;> simp [hi]
    simp [gain, hs, mm]
  · have hx := Real.sqrt_pos.mpr hz
    have ha := Real.sq_sqrt hn
    exact sub_nonpos.mpr ((upper_score T u g ht hx t
      ((mul_le_mul_of_nonneg_left he (sq_nonneg t)).trans ha.ge)).trans
      (Real.log_le_log (cosh_pos _) (lower_mg P u h hp hx t ha)))

lemma from_curvature (f d : ℝ → ℝ) (hf : f 0 = 0) (hd : d 0 = 0)
    (df : ∀ y, HasDerivAt f (d y) y) {c : ℝ} (hc : 0 < c)
    (dd : HasDerivAt d c 0) :
    ∃ r : ℝ, 0 < r ∧ ∀ y ∈ Ioo 0 r, 0 < f y := by
  have ht := dd.tendsto_slope_zero_right.eventually (lt_mem_nhds hc)
  obtain ⟨r,hr,h⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp ht
  refine ⟨r,hr,?_⟩
  intro y hy
  obtain ⟨x,hx,he⟩ := exists_hasDerivAt_eq_slope f d hy.1
    (fun x _ => (df x).continuousAt.continuousWithinAt) (fun x _ => df x)
  have hp : 0 < x⁻¹ • (d (0 + x) - d 0) := h ⟨hx.1, hx.2.trans hy.2⟩
  rw [zero_add, hd, sub_zero, smul_eq_mul, he, hf, sub_zero, sub_zero] at hp
  exact (div_pos_iff_of_pos_right hy.1).mp (pos_of_mul_pos_right hp (inv_pos.mpr hx.1).le)

def minor (P T u : I → ℝ) (t : ℝ) := score T u t - (mg P u t - 1)
def slopeG (P T u : I → ℝ) (t : ℝ) :=
  (∑ i, T i * ((sinh (t * u i) * u i) / cosh (t * u i))) -
  ∑ i, P i * (sinh (t * u i) * u i)

lemma d_minor (P T u : I → ℝ) (t : ℝ) : HasDerivAt (minor P T u) (slopeG P T u t) t := by
  have der (i : I) : HasDerivAt (fun s => cosh (s * u i)) (sinh (t * u i) * u i) t := by
    simpa using ((hasDerivAt_id' t).mul_const (u i)).cosh
  have h := HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
    ((der i).log (cosh_pos _).ne').const_mul (T i)
  have g := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (der i).const_mul (P i)
  exact h.fun_sub (g.sub_const 1)

lemma d_slopeG (P T u : I → ℝ) :
    HasDerivAt (slopeG P T u) (energy T u - energy P u) 0 := by
  have der (i : I) :
      HasDerivAt (fun s => sinh (s * u i) * u i) ((u i)^2) 0 := by
    simpa [sq] using (((hasDerivAt_id' (0:ℝ)).mul_const (u i)).sinh.mul_const (u i))
  have der' (i : I) : HasDerivAt (fun s => (sinh (s * u i) * u i) / cosh (s * u i)) (u i ^ 2) 0 := by
    simpa using (der i).fun_div ((hasDerivAt_id' 0).mul_const (u i)).cosh (cosh_pos _).ne'
  exact (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (der' i).const_mul (T i)).fun_sub
    (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (der i).const_mul (P i))

theorem profitable (P T u : I → ℝ) (h : ∀ i, 0 ≤ P i) (hp : ∑ i, P i = 1)
    (he : energy P u < energy T u) :
    ∃ r : ℝ, 0 < r ∧ ∀ t ∈ Ioo 0 r, 0 < gain P T u t := by
  obtain ⟨r,hr,H⟩ := from_curvature _ _ (by simp [minor, score, mg, hp])
    (by simp [slopeG]) (d_minor P T u) (sub_pos.mpr he) (d_slopeG P T u)
  refine ⟨r,hr,?_⟩
  intro t ht
  have hm : 0 < mg P u t := by
    apply lt_of_lt_of_le zero_lt_one
    calc
      (1 : ℝ) = ∑ i, P i := hp.symm
      _ ≤ _ := sum_le_sum fun i _ => le_mul_of_one_le_right (h i) (one_le_cosh _)
  exact (H t ht).trans_le (sub_le_sub_left (Real.log_le_sub_one_of_pos hm) _)

theorem split_iff (P T u : I → ℝ)
    (h : ∀ i, 0 ≤ P i) (hp : ∑ i, P i = 1)
    (g : ∀ i, 0 ≤ T i) (ht : ∑ i, T i = 1) :
    (∃ t, 0 < gain P T u t) ↔ energy P u < energy T u := by
  constructor
  · rintro ⟨t,ht'⟩
    exact lt_of_not_ge fun hn => ht'.not_ge (no_gain P T u h hp g ht hn t)
  · intro he
    obtain ⟨r,hr,hr'⟩ := profitable P T u h hp he
    exact ⟨r/2, hr' _ ⟨by linarith, by linarith⟩⟩

variable {J : Type} [Fintype J]
def joint (w : J → ℝ) (T : J → I → ℝ) (x : J × I) := w x.1 * T x.1 x.2
def pool (w : J → ℝ) (P T u : J → I → ℝ) (t : ℝ) :=
  ∑ j, w j * gain (P j) (T j) (u j) t

lemma joint_mass (w : J → ℝ) (T : J → I → ℝ) (hw : ∑ j, w j = 1) (ht : ∀ j, ∑ i, T j i = 1) :
    ∑ x, joint w T x = 1 := by
  simp [Fintype.sum_prod_type, joint, ← mul_sum, ht, hw]

lemma joint_energy (w : J → ℝ) (P u : J → I → ℝ) (hw : ∑ j, w j = 1)
    (hp : ∀ j, energy (P j) (u j) = 1) :
    energy (joint w P) (Function.uncurry u) = 1 := by
  unfold energy at *
  simp [Fintype.sum_prod_type, joint, mul_assoc, ← mul_sum, hp, hw]

lemma pool_eq (w : J → ℝ) (P T u : J → I → ℝ) (t : ℝ) :
    pool w P T u t = score (joint w T) (Function.uncurry u) t -
    ∑ j, w j * log (mg (P j) (u j) t) := by
  simp [pool, gain, score, Fintype.sum_prod_type, joint, mul_sub, sum_sub_distrib,
    mul_assoc, mul_sum]

theorem pool_iff (w : J → ℝ) (P T u : J → I → ℝ)
    (h : ∀ j, 0 ≤ w j) (hw : ∑ j, w j = 1)
    (hn : ∀ j i, 0 ≤ P j i) (hp : ∀ j, ∑ i, P j i = 1)
    (g : ∀ j i, 0 ≤ T j i) (ht : ∀ j, ∑ i, T j i = 1)
    (he : ∀ j, energy (P j) (u j) = 1) :
    (∃ t, 0 < pool w P T u t) ↔ 1 < energy (joint w T) (Function.uncurry u) := by
  constructor
  · rintro ⟨t,hgt⟩
    by_contra! hle
    by_cases hz : t = 0
    · simp [hz, pool, gain, mg, hp, score] at hgt
    have ha := abs_pos.mpr hz
    have h1 := upper_score (joint w T) (Function.uncurry u)
      (fun x => mul_nonneg (h _) (g _ _)) (joint_mass w T hw ht) ha t
      (by rw [sq_abs]; simpa using mul_le_mul_of_nonneg_left hle (sq_nonneg t))
    have h2 : log (cosh |t|) ≤ ∑ j, w j * log (mg (P j) (u j) t) := calc
      _ = ∑ j, w j * log (cosh |t|) := by rw [← sum_mul, hw, one_mul]
      _ ≤ _ := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
        (log_le_log (cosh_pos _) (lower_mg _ _ (hn j) (hp j) ha t
          (by rw [sq_abs, he, mul_one]))) (h j)
    rw [pool_eq] at hgt
    exact hgt.not_ge (sub_nonpos.mpr (h1.trans h2))
  · intro he'
    have hm : ∀ j t, 0 < mg (P j) (u j) t := by
      intro j t
      refine zero_lt_one.trans_le ?_
      calc
        (1 : ℝ) = ∑ i, P j i := (hp j).symm
        _ ≤ _ := sum_le_sum fun i _ => le_mul_of_one_le_right (hn j i) (one_le_cosh _)
    let M := joint w P
    let N := joint w T
    let U := Function.uncurry u
    have ha : energy M U < energy N U := by rw [show energy M U = 1 from joint_energy w P u hw he];exact he'
    have mb := joint_mass w P hw hp
    obtain ⟨r,hr,H⟩ := from_curvature (minor M N U) (slopeG M N U)
      (by simp [minor, score, mg, M, mb]) (by simp [slopeG])
      (d_minor M N U) (sub_pos.mpr ha) (d_slopeG M N U)
    let t := r/2
    have hs := H t ⟨by unfold t;linarith, by unfold t;linarith⟩
    refine ⟨t, ?_⟩
    rw [pool_eq]
    refine hs.trans_le (sub_le_sub_left ?_ _)
    calc
      _ ≤ ∑ j, w j * (mg (P j) (u j) t - 1) :=
        sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (hm j t)) (h j)
      _ = _ := by
        simp [mg, M, U, joint, Fintype.sum_prod_type, mul_sub, sum_sub_distrib,
          mul_sum, hw, mul_assoc]

/- Mixture identity in unnormalized coordinates. The ordinary gates are
   proportional to the shifted branch sums. -/
theorem gate_identity {a b A B : ℝ} (hA : 0 < A) (hB : 0 < B) :
    A / (A+B) * (a/A) + B / (A+B) * (b/B) = (a+b)/(A+B) := by
  have hsum : 0 < A+B := by positivity
  field_simp

theorem pair_identity (z d : ℝ) :
    (exp (z+d) + exp (z-d))/2 = exp z * cosh d := by
  rw [Real.cosh_eq, sub_eq_add_neg, exp_add, exp_add]
  ring

/- Finite reduction at the two-branch critical window. -/
theorem pair_cost (a b : ℝ) :
    max 0 ((a+b)/2) + max 0 ((a-b)/2) =
    max (max 0 a) ((a+|b|)/2) := by
  rcases le_total b 0 with h|h
  · rw [abs_of_nonpos h]
    simp only [max_def]
    split_ifs <;> linarith
  · rw [abs_of_nonneg h]
    simp only [max_def]
    split_ifs <;> linarith

theorem window_shift (l F d T g w z r : ℝ) :
    (F*d/2 + T*l/2 - T*r*(g/2+w/2+z)/4) +
    (-F*d/2 + T*l/2 - T*r*(g/2+w/2-z)/4) =
    T * (l - r*(g+w)/4) := by ring

theorem gram_pair (E W Z G H p : ℝ)
    (hp : 4 * p * G = W+E+2*Z) (hm : 4 * (1-p)*H = W+E-2*Z) :
    G+H = W+E - 2*(p-1/2)*(G-H) := by linarith

theorem finite_coercive (p y z b s C D : ℝ)
    (h : y+z ≤ 2*b) (hs : b ≤ s) (h0 : 2*s*b-b^2 = 1) :
    ((y-b)^2+(z-b)^2)/2+(s-C)*y+(s-D)*z ≤
    max 0 (p+y^2/2-C*y) + max 0 ((1-p)+z^2/2-D*z) := by
  have h1 := le_max_right (0:ℝ) (p+y^2/2-C*y)
  have h2 := le_max_right (0:ℝ) ((1-p)+z^2/2-D*z)
  nlinarith [mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr h)]

theorem absorb (x r e : ℝ) :
    -(e^2 * r^2 / 2) ≤ x^2 / 2 - e * |x| * r := by
  nlinarith [sq_nonneg (|x| - e*r),sq_abs x]

theorem gauss_overlap (t v k r q : ℝ)
    (hk : 0 < k) (ht : 0 < t) (eqn : v = 2*k*t*r) (lo : q^2 ≤ r) :
    q^2 ≤ v/(2*k*t) := by
  rw [eqn, mul_div_cancel_left₀ _ (show 2*k*t ≠ 0 by positivity)]
  exact lo

theorem no_lattice_escape (a b t : ℝ) (h : 0 < t)
    (ha : 0 ≤ a) (hb : a = 0 → b = 0) :
    0 < max (max 0 a) ((a+|t-b|)/2) := by
  rcases ha.eq_or_lt with he|he
  · rw [hb he.symm, sub_zero, abs_of_pos h]
    exact lt_of_lt_of_le (by linarith : 0 < (a+t)/2) (le_max_right _ _)
  · exact lt_of_lt_of_le he ((le_max_right _ _).trans (le_max_left _ _))

#print axioms split_iff
#print axioms pool_iff
#print axioms pair_identity
#print axioms pair_cost
#print axioms finite_coercive
#print axioms no_lattice_escape

def predict (P u : I → ℝ) (t : ℝ) (i : I) :=
  P i * cosh (t * u i) / mg P u t
def kl (T P : I → ℝ) := ∑ i, T i * log (T i / P i)

lemma predict_mass (P u : I → ℝ) (h : ∀ i, 0 < P i) (hp : ∑ i, P i = 1) (t : ℝ) :
    ∑ i, predict P u t i = 1 := by
  have hm : 0 < mg P u t := by
    apply lt_of_lt_of_le zero_lt_one
    calc
      (1 : ℝ) = ∑ i, P i := hp.symm
      _ ≤ _ := sum_le_sum fun i _ => le_mul_of_one_le_right (h i).le (one_le_cosh _)
  unfold predict
  simp_rw [div_eq_mul_inv]
  rw [← sum_mul]
  exact mul_inv_cancel₀ hm.ne'

lemma kl_identity (P T u : I → ℝ) (h : ∀ i, 0 < P i) (hp : ∑ i, P i = 1)
    (ht : ∑ i, T i = 1) (t : ℝ) :
    kl T P - kl T (predict P u t) = gain P T u t := by
  have hm : 0 < mg P u t := by
    apply lt_of_lt_of_le zero_lt_one
    calc
      (1 : ℝ) = ∑ i, P i := hp.symm
      _ ≤ _ := sum_le_sum fun i _ => le_mul_of_one_le_right (h i).le (one_le_cosh _)
  have hw : log (mg P u t) = ∑ i, T i * log (mg P u t) := by rw [← sum_mul,ht,one_mul]
  unfold kl gain score
  rw [hw,← sum_sub_distrib,← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  by_cases hz : T i = 0
  · simp [hz]
  have hc := Real.cosh_pos (t * u i)
  have hq : 0 < predict P u t i := div_pos (mul_pos (h i) hc) hm
  rw [Real.log_div hz (h i).ne', Real.log_div hz hq.ne']
  unfold predict
  rw [Real.log_div (mul_pos (h i) hc).ne' hm.ne',Real.log_mul (h i).ne' hc.ne']
  ring

theorem kl_split_iff (P T u : I → ℝ)
    (h : ∀ i, 0 < P i) (hp : ∑ i, P i = 1)
    (g : ∀ i, 0 ≤ T i) (ht : ∑ i, T i = 1) :
    (∃ t, kl T (predict P u t) < kl T P) ↔ energy P u < energy T u := by
  rw [← split_iff P T u (fun i => (h i).le) hp g ht]
  exact exists_congr fun t => by rw [← kl_identity P T u h hp ht,sub_pos]

theorem kl_pool_iff (w : J → ℝ) (P T u : J → I → ℝ)
    (h : ∀ j, 0 ≤ w j) (hw : ∑ j, w j = 1)
    (hn : ∀ j i, 0 < P j i) (hp : ∀ j, ∑ i, P j i = 1)
    (g : ∀ j i, 0 ≤ T j i) (ht : ∀ j, ∑ i, T j i = 1)
    (he : ∀ j, energy (P j) (u j) = 1) :
    (∃ t, ∑ j, w j * kl (T j) (predict (P j) (u j) t) < ∑ j, w j * kl (T j) (P j)) ↔
      1 < energy (joint w T) (Function.uncurry u) := by
  rw [← pool_iff w P T u h hw (fun j i => (hn j i).le) hp g ht he]
  apply exists_congr
  intro t
  rw [← sub_pos,← sum_sub_distrib]
  have eq : ∀ j, kl (T j) (P j) - kl (T j) (predict (P j) (u j) t) = gain (P j) (T j) (u j) t :=
    fun j => kl_identity _ _ _ (hn j) (hp j) (ht j) t
  simp_rw [← mul_sub,eq]
  rfl

theorem box_bound {a b c d u v q r : ℝ} (hc : |c-1| ≤ 1) (hd : |d| ≤ 1)
    (tangent_lb : q + u*(c-a)+v*(d-b) ≤ r) :
    q-r ≤ u*(a-1)+|u|+v*b+|v| := by
  have ha : -(u*(c-1)) ≤ |u| := by
    refine (neg_le_abs _).trans ?_
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) hc
  have hb : -(v*d) ≤ |v| := by
    refine (neg_le_abs _).trans ?_
    rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) hd
  linarith

theorem accepted_step (p q : ℝ) (hp : 0 < p) :
    p * min 1 (q / p) = min p q := by
  rcases le_total p q with h|h
  · rw [min_eq_left h,min_eq_left ((one_le_div hp).mpr h),mul_one]
  · rw [min_eq_right h,min_eq_right ((div_le_one hp).mpr h)]
    field_simp
#print axioms kl_split_iff
#print axioms kl_pool_iff
#print axioms box_bound
#print axioms accepted_step

theorem radius_pair_exact (m q x d a b : ℝ) :
    (1/2+d)*(1+(m+q)^2/2)-x/2*(m+q)*a +
    ((1/2-d)*(1+(m-q)^2/2)-x/2*(m-q)*b) =
      1+(m^2+q^2)/2 + 2*m*d*q - x/2*(m*(a+b)+q*(a-b)) := by ring

theorem root_remainder (a d : ℝ) (h : a^2 = 1+2*d) :
    (a-(1+d-d^2/2))*(a+(1+d-d^2/2)) = d^3-d^4/4 := by
  nlinarith only [h]

theorem radius_slack (T m q r : ℝ) (h : m^2+q^2+r=T^2) :
    2*T*(T-m) = q^2+r+(T-m)^2 := by nlinarith only [h]

theorem second_order_pair (T x d q r : ℝ) (ht : 0 < T) :
    2*T*d*q-r/2+x*((q^2+r)/(2*T)+T*d^2/2-d*q) =
      2*T*d*q + x*(q-T*d)^2/(2*T)+(x/T-1)*r/2 := by
  field_simp
  ring

theorem odd_penalty (T x h d : ℝ) (ht : 0 < T) (hx : T < x) (hh : 0 < h)
    (hd : (1:ℝ)/4 ≤ d^2) :
    (2*T*h + x*(h-T)^2/(2*T))/4 ≤ 2*T*d*(h*d)+x*(h*d-T*d)^2/(2*T) := by
  have hx' : 0 < x := ht.trans hx
  have h0 : 0 ≤ 2*T*h + x*(h-T)^2/(2*T) := by positivity
  calc
    _ = (2*T*h + x*(h-T)^2/(2*T)) * (1/4) := by ring
    _ ≤ (2*T*h + x*(h-T)^2/(2*T)) * d^2 := mul_le_mul_of_nonneg_left hd h0
    _ = _ := by ring

#print axioms radius_pair_exact
#print axioms root_remainder
#print axioms radius_slack
#print axioms second_order_pair
#print axioms odd_penalty
end SharedFollowup
