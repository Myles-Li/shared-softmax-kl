import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Shared
open Finset Real
variable {I J : Type} [Fintype I] [Fintype J]

def mix (w : J → ℝ) (p : J → I → ℝ) (i : I) := ∑ j, w j * p j i

def risk (π P : I → ℝ) := ∑ i, π i * log (π i / P i)

def free (u t : ℝ) := if t ≤ u then 1 + t^2 / 2 else u*t

def cost (s q : ℝ) := max 0 (1 + s^2 / 2 - s*q)

omit [Fintype I] in
theorem choose_branch [Nonempty J] (w : J → ℝ) (p : J → I → ℝ)
    (hw : ∀ j, 0 ≤ w j) (mass : ∑ j, w j = 1) (i : I) :
    ∃ j, mix w p i ≤ p j i := by
  obtain ⟨j,_,h⟩ := exists_max_image univ (fun j => p j i) univ_nonempty
  refine ⟨j, ?_⟩
  calc
    _ ≤ ∑ l, w l * p j i := sum_le_sum fun l hl => mul_le_mul_of_nonneg_left (h l hl) (hw l)
    _ = _ := by rw [← sum_mul, mass, one_mul]

theorem spectral (a : I → J) (q : J → I → ℝ) (C : ℝ)
    (hs : ∀ j, ∑ i, q j i ^ 2 ≤ C) :
    ∑ i, q (a i) i ^ 2 ≤ (Fintype.card J : ℝ) * C := by
  calc
    _ ≤ ∑ i, ∑ j, q j i ^ 2 :=
      sum_le_sum fun i _ => single_le_sum (fun j _ => sq_nonneg (q j i)) (mem_univ (a i))
    _ = ∑ j, ∑ i, q j i ^ 2 := sum_comm
    _ ≤ ∑ _j : J, C := sum_le_sum fun j _ => hs j
    _ = _ := by simp

theorem clip (u t q : ℝ) (hu : u^2 = 2) (hp : 0 ≤ u) :
    cost (min t u) q ≤ max 0 (free u t - t*q) := by
  unfold cost free
  split
  next h => rw [min_eq_left h]
  next h =>
    have ht := le_of_not_ge h
    rw [min_eq_right ht]
    refine max_le (le_max_left ..) ?_
    by_cases hq : q ≤ u
    · apply le_trans _ (le_max_right ..)
      nlinarith [mul_nonneg (sub_nonneg.mpr ht) (sub_nonneg.mpr hq)]
    · apply le_trans _ (le_max_left ..)
      nlinarith [mul_nonneg hp (sub_nonneg.mpr (le_of_not_ge hq))]

theorem local_bound (L K e p P u t q z Z : ℝ)
    (hL : 0 < L) (hK : 0 < K) (hp : 0 < p) (hP : 0 < P)
    (hu : u^2 = 2) (hup : 0 ≤ u)
    (hs : z ≤ L*(t*q)) (hz : log K + L*free u t - e ≤ Z)
    (hm : P ≤ exp (z-Z)) (he : 0 ≤ e) :
    p * (L * cost (min t u) q) - (p*e + 1/K + P) ≤ p * log (p/P) := by
  have hl := log_le_log hP hm
  rw [log_exp] at hl
  have aux (x y : ℝ) (hx : 0 < x) (hy : 0 < y) :
      x*(log y - log x) ≤ y := by
    have h := log_le_sub_one_of_pos (div_pos hy hx)
    rw [log_div hy.ne' hx.ne'] at h
    have := mul_le_mul_of_nonneg_left h hx.le
    rw [mul_sub, mul_sub, mul_div_cancel₀ _ hx.ne'] at this
    linarith
  have h1 := aux p P hp hP
  have h2 := aux p (1/K) hp (by positivity)
  rw [one_div, log_inv] at h2
  rw [log_div hp.ne' hP.ne']
  rw [one_div]
  have hc := clip u t q hu hup
  rw [le_max_iff] at hc
  rcases hc with h|h
  · have := mul_nonpos_of_nonneg_of_nonpos (mul_pos hp hL).le h
    nlinarith [mul_nonneg hp.le he, inv_pos.mpr hK]
  · have h3 : L * cost (min t u) q ≤ -log P - log K + e := by
      linarith [mul_le_mul_of_nonneg_left h hL.le]
    linarith [mul_le_mul_of_nonneg_left h3 hp.le]

theorem adaptive (π : I → ℝ) (w : J → ℝ) (p : J → I → ℝ)
    (a : I → J) (t Z : J → ℝ) (z q : J → I → ℝ) (L K e u : ℝ)
    (hL : 0 < L) (hK : 0 < K) (hu : u^2 = 2) (hup : 0 ≤ u)
    (he : 0 ≤ e) (hπ : ∀ i, 0 < π i) (hn : ∑ i, π i = 1)
    (hP : ∀ i, 0 < mix w p i) (hm : ∑ i, mix w p i ≤ 1)
    (hcard : (Fintype.card I : ℝ) = K)
    (ha : ∀ i, mix w p i ≤ p (a i) i)
    (hs : ∀ j i, z j i ≤ L*(t j*q j i))
    (hz : ∀ j, log K + L*free u (t j) - e ≤ Z j)
    (hl : ∀ j i, p j i = exp (z j i-Z j)) :
    L * (∑ i, π i * cost (min (t (a i)) u) (q (a i) i)) - (e + 2)
      ≤ risk π (mix w p) := by
  have step (i : I) := local_bound L K e (π i) (mix w p i) u (t (a i)) (q (a i) i)
    (z (a i) i) (Z (a i)) hL hK (hπ i) (hP i) hu hup (hs _ _) (hz _)
    ((ha i).trans_eq (hl _ _)) he
  have total := sum_le_sum (s := univ) (fun i _ => step i)
  simp only [sum_sub_distrib, sum_add_distrib, ← sum_mul, hn, one_mul,
    sum_const, card_univ, nsmul_eq_mul, hcard, mul_one_div, div_self hK.ne'] at total
  unfold risk
  rw [mul_sum]
  simp_rw [mul_left_comm L (π _)]
  linarith

theorem tangent (x b s q : ℝ) (hx : 0 < x) (hb : 0 < b) (hbx : b ≤ x)
    (hc : x = b ∨ s^2 ≤ b^2) :
    2*x*(1-x*b+b^2/2) + b*(x^2-q^2) ≤ 2*x*cost s q := by
  have h : 0 ≤ (x-b)*(b^2-s^2) := by
    rcases hc with h|h
    · rw [h]; simp
    · exact mul_nonneg (sub_nonneg.mpr hbx) (sub_nonneg.mpr h)
  have e : 2*x*(1-x*b+b^2/2) + b*(x^2-q^2) ≤ 2*x*(1+s^2/2-s*q) := by
    apply le_of_mul_le_mul_left _ hb
    linarith [sq_nonneg (b*q-x*s), mul_nonneg hx.le h]
  exact e.trans (mul_le_mul_of_nonneg_left (le_max_right ..) (by positivity))

theorem curve (s q : I → ℝ) (x b : ℝ) (hx : 0 < x) (hb : 0 < b)
    (hbx : b ≤ x) (hc : ∀ i, x = b ∨ s i ^ 2 ≤ b^2)
    (hs : ∑ i, q i ^ 2 ≤ Fintype.card I * x^2) :
    Fintype.card I * (1-x*b+b^2/2) ≤ ∑ i, cost (s i) (q i) := by
  have total := sum_le_sum (s := univ) fun i _ => tangent x b (s i) (q i) hx hb hbx (hc i)
  simp only [sum_add_distrib, ← mul_sum, sum_sub_distrib, sum_const,
    card_univ, nsmul_eq_mul] at total
  apply le_of_mul_le_mul_left _ (show 0 < 2*x by positivity)
  linarith [mul_le_mul_of_nonneg_left hs hb.le]

theorem mass_split (m M H B c : ℝ) (hc : 0 < c) (hm : m < 1/2)
    (hH : B < H) (hM : M = m*H+(1-m)*B) :
    (1-c*M) - (1-c*(H+B)/2) = c*(H-B)*(1/2-m) ∧
    1-c*(H+B)/2 < 1-c*M := by
  rw [hM]
  constructor
  · ring
  · linarith [mul_pos (mul_pos hc (sub_pos.mpr hH)) (sub_pos.mpr hm)]

theorem allocation (f c : ℝ) (h : 0 < f) (h' : f < 1) (hc : c ≤ f*(1-f)) :
    c/f + c/(1-f) ≤ 1 := by
  have hf := sub_pos.mpr h'
  field_simp
  linarith

theorem uniform [Nonempty J] (w : J → ℝ) (p : J → I → ℝ)
    (t Z : J → ℝ) (z q : J → I → ℝ) (L K e u x b : ℝ)
    (hL : 0 < L) (hK : 0 < K) (hu : u^2 = 2) (hup : 0 ≤ u)
    (he : 0 ≤ e) (hw : ∀ j, 0 ≤ w j) (hn : ∑ j, w j = 1)
    (hP : ∀ i, 0 < mix w p i) (hm : ∑ i, mix w p i ≤ 1)
    (hcard : (Fintype.card I : ℝ) = K)
    (hs : ∀ j i, z j i ≤ L*(t j*q j i))
    (hz : ∀ j, log K + L*free u (t j) - e ≤ Z j)
    (hl : ∀ j i, p j i = exp (z j i-Z j))
    (C : ℝ) (hC : ∀ j, ∑ i, q j i ^ 2 ≤ C)
    (hx : 0 < x) (hb : 0 < b) (hbx : b ≤ x)
    (hc : ∀ j, x = b ∨ (min (t j) u)^2 ≤ b^2)
    (hbudget : Fintype.card J * C ≤ K*x^2) :
    L * (1-x*b+b^2/2) - (e+2) ≤ risk (fun _ => 1/K) (mix w p) := by
  choose a ha using choose_branch w p hw hn
  have h := adaptive (fun _ => 1/K) w p a t Z z q L K e u hL hK hu hup he
    (fun _ => by positivity) (by simp [hcard,hK.ne']) hP hm hcard ha hs hz hl
  have H := curve (fun i => min (t (a i)) u) (fun i => q (a i) i) x b hx hb hbx
    (fun i => hc (a i)) ((spectral a q C hC).trans (by rw [hcard]; exact hbudget))
  rw [hcard] at H
  apply le_trans _ h
  refine sub_le_sub ?_ le_rfl
  apply mul_le_mul_of_nonneg_left _ hL.le
  rw [← mul_sum, one_div, ← div_eq_inv_mul, le_div_iff₀ hK, mul_comm]
  exact H

theorem fitted_upper (π P y : I → ℝ) (L K e : ℝ)
    (hπ : ∀ i, 0 < π i) (hn : ∑ i, π i = 1) (hp : ∀ i, 0 < P i)
    (hK : 0 < K) (hs : ∀ i, log K + log (P i) ≥
        max 0 (log (K*π i)) - L*y i - e) :
    risk π P ≤ L * (∑ i, π i * y i) + e := by
  calc
    _ ≤ ∑ i, π i * (L*y i + e) := by
      apply sum_le_sum
      intro i _
      apply mul_le_mul_of_nonneg_left _ (hπ i).le
      rw [log_div (hπ i).ne' (hp i).ne']
      have h := hs i
      rw [log_mul hK.ne' (hπ i).ne'] at h
      linarith [le_max_right (0:ℝ) (log K + log (π i))]
    _ = _ := by
      simp_rw [mul_add, mul_left_comm (π _) L]
      rw [sum_add_distrib, ← mul_sum, ← sum_mul, hn, one_mul]

/-- Squared hinge certificate at a putative boundary minimum.
The first scalar identity is the active-residual inner product.
The second is stationarity on the radius-R ball. -/
theorem correction (gap r : I → ℝ) (R σ g normR : ℝ)
    (hR : 0 ≤ R) (hr : 0 < normR) (hr' : ∑ i, r i ^ 2 = normR^2)
    (hn : ∀ i, 0 ≤ r i)
    (hsv : σ * normR ≤ g)
    (hsmall : ∑ i, (max 0 (gap i)) ^ 2 < (R*σ)^2)
    (hσ : 0 ≤ σ)
    (hstat : ∑ i, r i * gap i = normR^2 + R*g) : False := by
  let b := fun i => max 0 (gap i)
  have h1 : R * (σ * normR) ≤ ∑ i, r i * b i := by
    calc
      _ ≤ normR^2 + R*g := by linarith [mul_le_mul_of_nonneg_left hsv hR, sq_nonneg normR]
      _ = _ := hstat.symm
      _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (le_max_right ..) (hn i)
  have h2 := sum_mul_sq_le_sq_mul_sq univ r b
  rw [hr'] at h2
  have h3 := pow_le_pow_left₀ (show 0 ≤ R*(σ*normR) by positivity) h1 2
  have h4 := mul_lt_mul_of_pos_left hsmall (sq_pos_of_pos hr)
  change normR^2 * (∑ i, b i ^ 2) < _ at h4
  linarith

/-- The positive logarithmic lift has small quadratic cost even with spikes. -/
theorem lift_bound (w : I → ℝ) (hw : ∀ i, 0 < w i) :
    (∑ i, (max 0 (log (w i)))^2) ≤ 4 * ∑ i, w i := by
  rw [mul_sum]
  apply sum_le_sum
  intro i _
  have hi := hw i
  have ht := log_le_sub_one_of_pos (sqrt_pos_of_pos hi)
  rw [log_sqrt hi.le] at ht
  have e : max 0 (log (w i)) ≤ 2 * √(w i) := by
    apply max_le (by positivity)
    linarith
  have h2 := pow_le_pow_left₀ (le_max_left 0 (log (w i))) e 2
  nlinarith [sq_sqrt hi.le]

/-- Uniform allocation. A branch has group sqrt-fraction a, radius t
and scaled length a*t. The gain on that group is at most
sqrt(c)*a*t - (a*t)^2/2. -/
theorem total_cap (a t : J → ℝ) (R : ℝ)
    (ha : ∑ j, a j ^ 2 = 1) (ht : ∑ j, t j ^ 2 ≤ R^2) (hr : 0 ≤ R) :
    ∑ j, a j*t j ≤ R := by
  have h := sum_mul_sq_le_sq_mul_sq univ a t
  rw [ha, one_mul] at h
  nlinarith

theorem joint (y : J → ℝ) (s b : ℝ)
    (hb : b ≤ s) (hm : s = b ∨ (∑ j, y j) ≤ Fintype.card J * b) :
    (∑ j, s*y j) - (∑ j, (y j)^2)/2 ≤
      Fintype.card J * (s*b-b^2/2) := by
  have h := sum_nonneg (s := univ) (fun j _ => sq_nonneg (y j - b))
  simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum,
    sum_const, card_univ, nsmul_eq_mul] at h
  rw [← mul_sum]
  rcases hm with e|e
  · subst s; linarith
  · linarith [mul_nonneg (sub_nonneg.mpr hb) (sub_nonneg.mpr e)]

/-- Dual two-population split for the critical lower bound. -/
theorem split_dual (a x y : ℝ) (ha : 0 < a) (hb : a < 1) :
    a * (x-log a) + (1-a)*(y-log (1-a)) ≤ log (exp x + exp y) := by
  let Z := exp x + exp y
  have hz : 0 < Z := by unfold Z; positivity
  have aux (v p : ℝ) (hp : 0 < p) :
      p*(v - log p - log Z) ≤ exp v / Z - p := by
    have h := log_le_sub_one_of_pos (div_pos (div_pos (exp_pos v) hz) hp)
    rw [log_div (div_pos (exp_pos v) hz).ne' hp.ne', log_div (exp_pos v).ne' hz.ne', log_exp] at h
    have he := mul_le_mul_of_nonneg_left h hp.le
    rw [mul_sub p (_ / p), mul_div_cancel₀ _ hp.ne'] at he
    linarith
  have h1 := aux x a ha
  have h2 := aux y (1-a) (sub_pos.mpr hb)
  have h3 : exp x / Z + exp y / Z = 1 := by rw [← add_div]; exact div_self hz.ne'
  change _ ≤ log Z
  linarith


/-- Entropy certificate for a convex one-head fit, in nats. H is the
difference between the entropy of a matching law and target entropy. -/
theorem moment (p q : I → ℝ) (P r : J → ℝ) (s : I → ℝ) (z : J → ℝ)
    (Z : ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (hr : ∀ j, 0 ≤ r j)
    (hP : ∀ j, 0 < P j) (pm : ∑ i, p i = 1) (rm : ∑ j, r j = 1)
    (Pm : ∑ j, P j = 1) (hl : ∀ i, log (q i) = s i-Z)
    (hl' : ∀ j, log (P j) = z j-Z)
    (matched : ∑ i, p i*s i = ∑ j, r j*z j) :
    (∑ i, p i*log (p i)) - (∑ j, r j*log (r j)) ≤ risk p q := by
  have point (j : J) : r j * (z j-Z-log (r j)) ≤ P j - r j := by
    rcases (hr j).eq_or_lt with hz|hpos
    · rw [← hz, zero_mul, sub_zero]
      exact (hP j).le
    have h := log_le_sub_one_of_pos (div_pos (hP j) hpos)
    rw [log_div (hP j).ne' hpos.ne', hl'] at h
    apply le_trans (mul_le_mul_of_nonneg_left h (hr j))
    rw [mul_sub, mul_div_cancel₀ _ hpos.ne', mul_one]
  have total := sum_le_sum (s := univ) fun j _ => point j
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, Pm, rm] at total
  unfold risk
  simp_rw [log_div (hp _).ne' (hq _).ne', hl, mul_sub]
  rw [sum_sub_distrib, sum_sub_distrib, ← sum_mul, pm, matched]
  linarith

/-- A feasible lower envelope on assigned output probabilities,
including the strict high-capacity regime. -/
theorem domination (π P : I → ℝ) (K : ℝ)
    (hπ : ∀ i, 0 < π i) (hP : ∀ i, 0 < P i) (hn : ∑ i, π i = 1)
    (hdom : ∀ i, π i ≤ P i*K) : risk π P ≤ log K := by
  calc
    _ ≤ ∑ i, π i * log K := by
      apply sum_le_sum
      intro i _
      apply mul_le_mul_of_nonneg_left _ (hπ i).le
      apply log_le_log (div_pos (hπ i) (hP i))
      rw [div_le_iff₀ (hP i), mul_comm]
      exact hdom i
    _ = _ := by rw [← sum_mul, hn, one_mul]

theorem normalized_upper (L b x : ℝ) (hL : 0 < L)
    (R : ℝ) (hr : 0 < R) (h : R ≤ exp (L*(1-x*b+b^2/2))) :
    log (1+R) ≤ log 2 + L*max 0 (1-x*b+b^2/2) := by
  let M := L*max 0 (1-x*b+b^2/2)
  have hM : 0 ≤ M := mul_nonneg hL.le (le_max_left ..)
  have hp : 1 ≤ exp M := Real.one_le_exp_iff.mpr hM
  have h1 : R ≤ exp M := h.trans
    (exp_le_exp.mpr (mul_le_mul_of_nonneg_left (le_max_right ..) hL.le))
  have hh := log_le_log (show 0 < 1+R by linarith)
    (show 1+R ≤ 2*exp M by linarith)
  rw [log_mul (by linarith : (2:ℝ) ≠ 0) (exp_pos M).ne', log_exp] at hh
  exact hh

/-- Per-word clipping and the single common multiplier solve the allocation
for a fixed group. The sign condition follows from z = min(cap, weight / λ). -/
theorem waterfill (w z y : I → ℝ) (lam : ℝ) (hl : 0 ≤ lam)
    (hs : ∀ i, (w i-lam*z i)*(y i-z i) ≤ 0)
    (hc : ∑ i, y i^2 ≤ ∑ i, z i^2) :
    ∑ i, w i*y i ≤ ∑ i, w i*z i := by
  have point (i : I) : 2*(w i*y i-w i*z i) ≤ lam*(y i^2-z i^2) := by
    linarith [hs i, mul_nonneg hl (sq_nonneg (y i-z i))]
  have h := sum_le_sum (s := univ) fun i _ => point i
  simp only [← mul_sum, sum_sub_distrib] at h
  linarith [mul_le_mul_of_nonneg_left hc hl]

/-- Quadratic loss from the cap on the mean effective radius. -/
theorem budget_min (x b t : ℝ) (hbx : b ≤ x) (ht : b = x ∨ t ≤ b) :
    1 - x*b + b^2/2 ≤ 1 - x*t + t^2/2 := by
  rcases ht with h|h
  · rw [h]; nlinarith [sq_nonneg (x-t)]
  · nlinarith [sq_nonneg (b-t), mul_nonneg (sub_nonneg.mpr hbx) (sub_nonneg.mpr h)]

/-- Grid rounding keeps the score below the new ceiling. -/
theorem downscale (s t z : ℝ) (hs : 0 ≤ s) (hst : s ≤ t) (ht : 0 < t)
    (hu : t^2 ≤ 2) (hz : z ≤ 1+t^2/2) :
    z*(s/t) ≤ 1+s^2/2 := by
  have hh : s*t ≤ 2 := by nlinarith [mul_le_mul_of_nonneg_right hst ht.le]
  rw [← mul_div_assoc, div_le_iff₀ ht]
  linarith [mul_le_mul_of_nonneg_right hz hs, mul_nonneg (sub_nonneg.mpr hst)
    (sub_nonneg.mpr hh)]

/-- A finite strict-side inequality independent of the target entropy. -/
theorem near_zero (π P : I → ℝ) (δ : ℝ) (hπ : ∀ i, 0 < π i)
    (hP : ∀ i, 0 < P i) (hn : ∑ i, π i = 1)
    (hm : ∑ i, P i ≤ 1) (hd : 0 ≤ δ) (hf : ∀ i, π i ≤ P i*(1+δ)) :
    0 ≤ risk π P ∧ risk π P ≤ δ := by
  constructor
  · have hn' (i : I) : π i-P i ≤ π i*log (π i/P i) := by
      have h := log_le_sub_one_of_pos (div_pos (hP i) (hπ i))
      rw [log_div (hP i).ne' (hπ i).ne'] at h
      have he := mul_le_mul_of_nonneg_left h (hπ i).le
      rw [mul_sub (π i) (_ / π i), mul_div_cancel₀ _ (hπ i).ne'] at he
      rw [log_div (hπ i).ne' (hP i).ne']
      linarith
    have h := sum_le_sum (s := univ) fun i _ => hn' i
    rw [sum_sub_distrib, hn] at h
    unfold risk
    linarith
  · have h := domination π P (1+δ) hπ hP hn hf
    linarith [log_le_sub_one_of_pos (show 0 < 1+δ by linarith)]

/-- The exact weighted construction with two masses. -/
theorem two_groups (c H B m : ℝ) (hc : 0 < c) (hH : B < H)
    (hm : 0 < m) (hm' : m < 1/2) :
    m*(1-c*H/(2*m)) + (1-m)*(1-c*B/(2*(1-m))) <
    1-c*(m*H+(1-m)*B) := by
  have hn : 0 < 1-m := by linarith
  have h := (mass_split m (m*H+(1-m)*B) H B c hc hm' hH rfl).2
  refine lt_of_eq_of_lt ?_ h
  field_simp
  ring

/-- The critical witness can be signed. Only its complementary law v
needs to be a probability. z is a target logit and out is the log of
the outside partition sum. -/
theorem critical (p q v z : I → ℝ) (a out : ℝ) (ha : 0 < a) (ha' : a < 1)
    (hv : ∀ i, 0 ≤ v i) (hvn : ∑ i, v i = 1)
    (hmatch : ∀ i, p i = a*q i+(1-a)*v i) :
    a*(out-log a) - (1-a)*log (1-a) - a*(∑ i, q i*z i) -
      (1-a)*(∑ i, v i*log (v i)) ≤
    log (exp out + ∑ i, exp (z i)) - ∑ i, p i*z i := by
  let Z := ∑ i, exp (z i)
  have hZ : 0 < Z := by
    by_cases hn : (univ : Finset I).Nonempty
    · exact sum_pos (fun i _ => exp_pos _) hn
    · rw [not_nonempty_iff_eq_empty.mp hn, sum_empty] at hvn
      linarith
  have h1 (i : I) : v i*(z i-log Z-log (v i)) ≤ exp (z i)/Z - v i := by
    rcases (hv i).eq_or_lt with hz|hpos
    · rw [← hz, zero_mul, sub_zero]
      exact (div_pos (exp_pos _) hZ).le
    have h := log_le_sub_one_of_pos (div_pos (div_pos (exp_pos (z i)) hZ) hpos)
    rw [log_div (div_pos (exp_pos _) hZ).ne' hpos.ne',
      log_div (exp_pos _).ne' hZ.ne', log_exp] at h
    have he := mul_le_mul_of_nonneg_left h (hv i)
    rw [mul_sub (v i) (_ / v i), mul_div_cancel₀ _ hpos.ne'] at he
    linarith
  have hh := sum_le_sum (s := univ) fun i _ => h1 i
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, div_eq_mul_inv, hvn, one_mul] at hh
  have hdiv : (∑ i, exp (z i))/Z = 1 := div_self hZ.ne'
  rw [div_eq_mul_inv] at hdiv
  rw [hdiv] at hh
  have ht := split_dual a out (log Z) ha ha'
  rw [exp_log hZ] at ht
  have heq : (∑ i, p i*z i) = a*(∑ i, q i*z i)+(1-a)*(∑ i, v i*z i) := by
    simp_rw [hmatch, add_mul, mul_assoc, sum_add_distrib, ← mul_sum]
  rw [heq]
  change _ ≤ log (exp out + Z) - _
  linarith [mul_le_mul_of_nonneg_left hh (sub_pos.mpr ha').le]


/-- The block cost can be clipped after summing log losses. The only
charge for negative log losses is the prediction mass on the block. -/
theorem block_clip (P : I → ℝ) (K d : ℝ) (hK : 0 < K)
    (hP : ∀ i, 0 < P i) (h : d ≤ ∑ i, -log (K * P i)) :
    max 0 d ≤ (∑ i, -log (K * P i)) + K * ∑ i, P i := by
  apply max_le
  · rw [mul_sum, ← sum_add_distrib]
    refine sum_nonneg fun i _ => ?_
    linarith [log_le_sub_one_of_pos (mul_pos hK (hP i))]
  · exact h.trans (le_add_of_nonneg_right (mul_nonneg hK.le
      (sum_nonneg fun i _ => (hP i).le)))

/-- Quantitative stability at the critical radius. p are the group
fractions, y are radii times square roots of fractions, s is the limiting
sqrt(c) and w is its signed shortfall from the finite-block value. -/
theorem window_stability (p y w : J → ℝ) (s b : ℝ)
    (hp : ∑ j, p j = 1) (crit : Fintype.card J * (s*b-b^2/2) = 1)
    (hs : b ≤ s) (cap : (∑ j, y j) ≤ Fintype.card J * b) :
    (∑ j, (y j-b)^2)/2 + (∑ j, w j*y j) ≤
      ∑ j, max 0 (p j + (y j)^2/2 - (s-w j)*y j) := by
  apply le_trans _ (sum_le_sum (s := univ) (fun j _ =>
    le_max_right 0 (p j + (y j)^2/2 - (s-w j)*y j)))
  simp only [sub_sq, sub_mul, sum_add_distrib, sum_sub_distrib, sum_const,
    card_univ, nsmul_eq_mul, hp, div_eq_mul_inv, ← sum_mul, ← mul_sum]
  linarith [mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr cap)]

/-- In an eigenbasis, a unit vector has squared coordinates a. The
inverse and direct quadratic forms agree to first order after reflection. -/
theorem inverse_remainder (a z : I → ℝ) (e : ℝ) (he : e ≤ 1/2)
    (ha : ∀ i, 0 ≤ a i) (hz : ∀ i, |z i| ≤ e) (hn : ∑ i, a i = 1) :
    0 ≤ (∑ i, a i / (1+z i)) - (1-∑ i, a i*z i) ∧
    (∑ i, a i / (1+z i)) - (1-∑ i, a i*z i) ≤ 2*e^2 := by
  have eq : (∑ i, a i / (1+z i)) - (1-∑ i, a i*z i) =
      ∑ i, a i * (z i ^ 2 / (1+z i)) := by
    conv_lhs => arg 2; arg 1; rw [← hn]
    rw [← sum_sub_distrib, ← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    have h : 0 < 1+z i := by linarith [(abs_le.mp (hz i)).1]
    field_simp
    ring
  rw [eq]
  constructor
  · refine sum_nonneg fun i _ => mul_nonneg (ha i) (div_nonneg (sq_nonneg _) ?_)
    linarith [(abs_le.mp (hz i)).1]
  · calc
      _ ≤ ∑ i, a i * (2*e^2) := by
        refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (ha i)
        have h : 1/2 ≤ 1+z i := by linarith [(abs_le.mp (hz i)).1]
        rw [div_le_iff₀ (by linarith : 0 < 1+z i)]
        have hh := pow_le_pow_left₀ (abs_nonneg _) (hz i) 2
        rw [sq_abs] at hh
        nlinarith [mul_le_mul_of_nonneg_left h (sq_nonneg e)]
      _ = _ := by rw [← sum_mul, hn, one_mul]

/-- Rebalance the groups by an amount proportional to their deviations
from the mean. This preserves total mass and equalizes all linear costs. -/
theorem rebalance (g : J → ℝ) (m F t h w : ℝ) (hF : 0 < F)
    (hm : ∑ j, g j = Fintype.card J * m) :
    let δ := fun j => t*h*(g j-m)/F
    (∑ j, δ j) = 0 ∧
    ∀ j, w + F/2*δ j - t*h/2*g j = w - t*h/2*m := by
  dsimp only
  constructor
  · simp_rw [div_eq_mul_inv]
    rw [← sum_mul, ← mul_sum, sum_sub_distrib, hm, sum_const, card_univ,
      nsmul_eq_mul, sub_self, mul_zero, zero_mul]
  · intro j
    field_simp
    ring

/-- The block denominator used by the matching construction. n is the
assigned size, k the target size, s the common logit and z the outside sum. -/
theorem block_upper (n k s z c : ℝ) (hn : 0 < n) (hk : n ≤ k)
    (hz : 0 ≤ z) (hc : k - n + z ≤ n * exp s * exp c) :
    1 ≤ k * ((n/k) * (exp s / (n*exp s + (k-n+z)))) * (1+exp c) := by
  have hk' : 0 < k := hn.trans_le hk
  have hd : 0 < n*exp s + (k-n+z) :=
    add_pos_of_pos_of_nonneg (by positivity) (add_nonneg (sub_nonneg.mpr hk) hz)
  rw [← mul_assoc k, mul_div_cancel₀ _ hk'.ne', ← mul_div_assoc, div_mul_eq_mul_div]
  rw [le_div_iff₀ hd]
  linarith

/-- The one-step lattice obstruction. x is a group count minus the
floor of the balanced size. u is the fractional part of that size. -/
theorem lattice (x u : ℝ) (hu : 0 ≤ u) (hu' : u ≤ 1)
    (hx : x ≤ 0 ∨ 1 ≤ x) :
    x*(1-u) ≤ max 0 (x-u) := by
  rcases hx with hx|hx
  · exact (mul_nonpos_of_nonpos_of_nonneg hx (sub_nonneg.mpr hu')).trans
      (le_max_left ..)
  · apply le_trans _ (le_max_right 0 (x-u))
    linarith [mul_nonneg (sub_nonneg.mpr hx) hu]

/-- Lower block estimate directly from dominance on the assigned indices,
a log-normalizer bound and a bound on the total assigned score. -/
theorem group_loss (P z : I → ℝ) (K Z L F e M : ℝ)
    (hK : 0 < K) (hp : ∀ i, 0 < P i) (hd : ∀ i, P i ≤ exp (z i - Z))
    (hz : log K + L*F - e ≤ Z) (hs : ∑ i, z i ≤ M) :
    max 0 (Fintype.card I * (L*F-e) - M) ≤
      (∑ i, -log (K * P i)) + K * ∑ i, P i := by
  apply block_clip P K _ hK hp
  calc
    _ ≤ ∑ i, ((L*F-e) - z i) := by
      rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
      linarith
    _ ≤ _ := by
      refine sum_le_sum fun i _ => ?_
      have hh := log_le_log (hp i) (hd i)
      rw [log_exp] at hh
      rw [log_mul hK.ne' (hp i).ne']
      linarith

/-- The first-order difference quotient for changing one group's size.
x and b are the new and old square roots of the fractions, F*b is the
coefficient of the linear term at the critical point. -/
theorem resize (x b F : ℝ) :
    F*x^2 - F*b*x = F/2*(x^2-b^2) + F/2*(x-b)^2 := by ring

/-- Alphabet overlap convexity used for the Gaussian comparison. -/
theorem overlap_split (a x y : ℝ) (ha : 0 ≤ a) (hb : a ≤ 1) :
    (a*x+(1-a)*y)^2 ≤ a*x^2 + (1-a)*y^2 := by
  linarith [mul_nonneg (mul_nonneg ha (sub_nonneg.mpr hb)) (sq_nonneg (x-y))]

/-- Exact identity for the two balanced Rayleigh quotients. The common
and contrast vectors are u and v, A is the scaled Gram perturbation.
No independence assumption is hidden in this algebra. -/
def quad (A : I → I → ℝ) (x : I → ℝ) :=
  ∑ i, ∑ j, x i * A i j * x j

theorem contrast (A : I → I → ℝ) (u v : I → ℝ) :
    quad A (fun i => u i+v i) + quad A (fun i => u i-v i) =
    2*(quad A u+quad A v) := by
  unfold quad
  rw [← sum_add_distrib, ← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_add_distrib, ← sum_add_distrib, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  ring

/-- The sixth-moment tail estimate for the signed complementary law.
Summing this inequality avoids a maximum-coordinate hypothesis. -/
theorem signed_tail (v : I → ℝ) :
    (∑ i, (max 0 (-v i))^2) ≤ ∑ i, (v i-1)^6 := by
  apply sum_le_sum
  intro i _
  rcases le_total 0 (v i) with h|h
  · rw [max_eq_left (by linarith : -v i ≤ 0)]
    simp only [zero_pow (by decide : 2 ≠ 0)]
    positivity
  · rw [max_eq_right (by linarith : 0 ≤ -v i)]
    have h1 : 1 ≤ 1-v i := by linarith
    have h2 : -v i ≤ (1-v i)^3 := by
      apply le_trans (by linarith : -v i ≤ 1-v i)
      nlinarith [mul_nonneg (by linarith : 0 ≤ 1-v i)
        (by nlinarith : 0 ≤ (1-v i)^2-1)]
    have hh := pow_le_pow_left₀ (by linarith : 0 ≤ -v i) h2 2
    convert hh using 1
    ring


end Shared

#print axioms Shared.choose_branch
#print axioms Shared.spectral
#print axioms Shared.clip
#print axioms Shared.local_bound
#print axioms Shared.adaptive
#print axioms Shared.tangent
#print axioms Shared.curve
#print axioms Shared.mass_split
#print axioms Shared.allocation
#print axioms Shared.uniform
#print axioms Shared.fitted_upper
#print axioms Shared.correction
#print axioms Shared.lift_bound
#print axioms Shared.total_cap
#print axioms Shared.joint
#print axioms Shared.split_dual
#print axioms Shared.moment
#print axioms Shared.domination
#print axioms Shared.normalized_upper
#print axioms Shared.waterfill
#print axioms Shared.budget_min
#print axioms Shared.downscale
#print axioms Shared.near_zero
#print axioms Shared.two_groups
#print axioms Shared.critical
#print axioms Shared.block_clip
#print axioms Shared.window_stability
#print axioms Shared.inverse_remainder
#print axioms Shared.rebalance
#print axioms Shared.block_upper
#print axioms Shared.lattice
#print axioms Shared.group_loss
#print axioms Shared.resize
#print axioms Shared.overlap_split
#print axioms Shared.contrast
#print axioms Shared.signed_tail
