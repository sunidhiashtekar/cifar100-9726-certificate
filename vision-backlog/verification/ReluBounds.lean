import Mathlib.Tactic.Linarith
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-! Local arithmetic rules used in `integer_bounds.py` and `dual_tree.py`.
The coefficients below denote real values after division by their grid scale.
These lemmas apply to a preactivation interval supplied by the caller.
-/
namespace VisionVerification

/-- Checking the lower endpoint against zero and the upper endpoint against
identity gives an upper line for the entire ReLU, including the kink. -/
theorem relu_line {l x u s b : ℝ} (hl : l ≤ x) (hu : x ≤ u)
    (hs : 0 ≤ s) (hs' : s ≤ 1) (hb₀ : 0 ≤ s*l + b) (hb₁ : u ≤ s*u + b) :
    max 0 x ≤ s*x + b := by
  apply max_le
  · linarith [mul_nonneg hs (sub_nonneg.mpr hl)]
  · linarith [mul_nonneg (sub_nonneg.mpr hs') (sub_nonneg.mpr hu)]

/-- Replacing a coefficient with an approximation incurs at most the product
of its error and the maximum absolute value of the parent activation. -/
theorem coefficient_rounding {a a' x ε M : ℝ} (ha : |a - a'| ≤ ε) (hx : |x| ≤ M) :
    a*x ≤ a'*x + ε*M := by
  have e := mul_le_mul ha hx (abs_nonneg x) (le_trans (abs_nonneg _) ha)
  rw [← abs_mul] at e
  linarith [le_abs_self ((a-a')*x)]

/-- A signed integer division truncating toward zero leaves a residual
strictly smaller in magnitude than one coefficient-grid unit. -/
theorem native_truncation (raw q : ℤ) (hq : 0 < q) :
    -q < raw - q * raw.tdiv q ∧ raw - q * raw.tdiv q < q := by
  have eqn := Int.mul_tdiv_add_tmod raw q
  constructor
  · linarith [Int.lt_tmod_of_pos raw hq]
  · linarith [Int.tmod_lt_of_pos raw hq]

/-- Exact specification of ceil_units in the C++ integer kernel, for signs
of the raw numerator on both sides of zero. -/
theorem native_ceiling (raw q : ℤ) (hq : 0 < q) :
    let c := raw.tdiv q + if 0 < raw.tmod q then 1 else 0
    raw ≤ q * c ∧ q * c < raw + q := by
  dsimp
  have eqn := Int.mul_tdiv_add_tmod raw q
  have below := Int.lt_tmod_of_pos raw hq
  have above := Int.tmod_lt_of_pos raw hq
  split <;> constructor <;> linarith

/-- Summing the coordinate allowances gives an upper transfer for an
arbitrary finite dot product, also when its coefficients have mixed signs. -/
theorem dot_rounding {ι : Type*} (t : Finset ι) (a a' x ε M : ι → ℝ)
    {budget : ℝ} (ha : ∀ i ∈ t, |a i - a' i| ≤ ε i)
    (hx : ∀ i ∈ t, |x i| ≤ M i) (hb : ∑ i ∈ t, ε i * M i ≤ budget) :
    ∑ i ∈ t, a i*x i ≤ (∑ i ∈ t, a' i*x i) + budget := by
  calc
    _ ≤ ∑ i ∈ t, (a' i*x i + ε i*M i) :=
      Finset.sum_le_sum fun i hi => coefficient_rounding (ha i hi) (hx i hi)
    _ = _ := Finset.sum_add_distrib
    _ ≤ _ := add_le_add_right hb _

/-- A nonnegative multiplier may use h ≥ x on any branch. When the active
branch imposes h = x, the multiplier can also be negative. The cap can be
set to zero on an inactive branch. -/
theorem relu_dual_transfer {x h s b a p q cap : ℝ}
    (hx : x ≤ h) (h₀ : 0 ≤ h) (hc : h ≤ cap) (hline : h ≤ s*x+b)
    (hp : 0 ≤ p ∨ h = x) (hq : 0 ≤ q) :
    a*h ≤ (-p+q*s)*x + q*b + max 0 (a+p-q)*cap := by
  have first : 0 ≤ p*(h-x) := by
    rcases hp with hp | heq
    · exact mul_nonneg hp (sub_nonneg.mpr hx)
    · simp [heq]
  have second := mul_nonneg hq (sub_nonneg.mpr hline)
  have residual := mul_le_mul (le_max_right 0 (a+p-q)) hc h₀ (le_max_left _ _)
  linarith

/-- A comparison holds on a parent region when it holds on each of the
closed half-regions defined by the sign of a preactivation. -/
theorem cover_split {X : Type*} (P : X → Prop) (z : X → ℝ) (good : X → Prop)
    (on : ∀ x, P x → 0 ≤ z x → good x) (off : ∀ x, P x → z x ≤ 0 → good x) :
    ∀ x, P x → good x := by
  intro x hx
  rcases le_total 0 (z x) with h | h
  · exact on x hx h
  · exact off x hx h

/-- A certificate tree stores a bound on each region, including the parent.
An empty subtree inherits the previous bound, as in cover_bounds.py. -/
inductive BoundTree where
  | inherited
  | leaf (upper : ℝ)
  | split (gate : Nat) (upper : ℝ) (on off : BoundTree)

def BoundTree.bound : BoundTree → ℝ → ℝ
  | .inherited, parent => parent
  | .leaf u, parent => min u parent
  | .split _ u on off, parent => max (on.bound (min u parent)) (off.bound (min u parent))

def BoundTree.Valid {X : Type*} (score : X → ℝ) (z : Nat → X → ℝ) :
    BoundTree → (X → Prop) → Prop
  | .inherited, _ => True
  | .leaf u, P => ∀ x, P x → score x ≤ u
  | .split j u on off, P =>
    (∀ x, P x → score x ≤ u) ∧ on.Valid score z (fun x => P x ∧ 0 ≤ z j x) ∧
    off.Valid score z (fun x => P x ∧ z j x ≤ 0)

/-- Every admissible input satisfies the maximum of the two child bounds,
with the sharper ancestor bound retained along each path. -/
theorem BoundTree.sound {X : Type*} (score : X → ℝ) (z : Nat → X → ℝ)
    (t : BoundTree) (P : X → Prop) (parent : ℝ)
    (hp : ∀ x, P x → score x ≤ parent) (hv : t.Valid score z P) :
    ∀ x, P x → score x ≤ t.bound parent := by
  induction t generalizing P parent with
  | inherited => exact hp
  | leaf u => exact fun x hx => le_min (hv x hx) (hp x hx)
  | split j u on off ihOn ihOff =>
    obtain ⟨here, goodOn, goodOff⟩ := hv
    have parentBound : ∀ x, P x → score x ≤ min u parent :=
      fun x hx => le_min (here x hx) (hp x hx)
    intro x hx
    rcases le_total 0 (z j x) with active | inactive
    · apply le_max_of_le_left
      exact ihOn _ _ (fun y hy => parentBound y hy.1) goodOn x ⟨hx, active⟩
    · apply le_max_of_le_right
      exact ihOff _ _ (fun y hy => parentBound y hy.1) goodOff x ⟨hx, inactive⟩

/-- A nonnegative multiple of the rival margin can raise a probe objective
on any input where that rival can tie the reference. -/
theorem conditional_probe {z margin weight bound : ℝ}
    (hw : 0 ≤ weight) (hm : 0 ≤ margin) (h : z + weight * margin ≤ bound) :
    z ≤ bound := by
  linarith [mul_nonneg hw hm]

/-- A nonnegative bound proved on all possible violations bounds the full box. -/
theorem conditional_margin {X : Type*} (f : X → ℝ) (P : X → Prop) {u : ℝ}
    (hu : 0 ≤ u) (h : ∀ x, P x → 0 ≤ f x → f x ≤ u) :
    ∀ x, P x → f x ≤ u := by
  intro x hx
  rcases le_total 0 (f x) with nonneg | nonpos
  · exact h x hx nonneg
  · exact le_trans nonpos hu

/-- A plane bounding both pieces of a rectifier also bounds its output.
The replay obtains its two premises by maximizing linear functions on a box. -/
theorem relu_envelope {z affine plane intercept : ℝ}
    (hz : z ≤ affine) (hoff : -plane ≤ intercept)
    (hon : affine - plane ≤ intercept) :
    max 0 z ≤ plane + intercept := by
  apply max_le <;> linarith

/-- Adding nonnegative multiples of valid cuts preserves an upper bound for
the original score. The affine combination is rounded and replayed separately. -/
theorem weighted_cuts {ι : Type*} (t : Finset ι) (weight slack : ι → ℝ)
    {score bound : ℝ} (hw : ∀ i ∈ t, 0 ≤ weight i)
    (hs : ∀ i ∈ t, 0 ≤ slack i)
    (h : score + ∑ i ∈ t, weight i * slack i ≤ bound) : score ≤ bound := by
  have hp : 0 ≤ ∑ i ∈ t, weight i * slack i :=
    Finset.sum_nonneg (fun i hi => mul_nonneg (hw i hi) (hs i hi))
  linarith

/-- An upper bound valid for every active subset bounds the weighted sum of
rectified outputs. The integer replay enumerates subsets in groups of up to eight. -/
theorem joint_relu_support {ι : Type*} (t : Finset ι) (w z a : ι → ℝ)
    (plane bound : ℝ) (hw : ∀ i ∈ t, 0 ≤ w i)
    (hz : ∀ i ∈ t, z i ≤ a i)
    (hh : ∀ s : Finset ι, s ⊆ t → (∑ i ∈ s, w i * a i) - plane ≤ bound) :
    (∑ i ∈ t, w i * max 0 (z i)) - plane ≤ bound := by
  classical
  let s := t.filter (fun i => 0 ≤ z i)
  have he : (∑ i ∈ t, w i * max 0 (z i)) ≤ ∑ i ∈ s, w i * a i := by
    dsimp [s]
    rw [Finset.sum_filter]
    apply Finset.sum_le_sum
    intro i hi
    split_ifs with h
    · rw [max_eq_right h]
      exact mul_le_mul_of_nonneg_left (hz i hi) (hw i hi)
    · rw [max_eq_left (le_of_lt (lt_of_not_ge h)), mul_zero]
  exact le_trans (sub_le_sub_right he _) (hh s (Finset.filter_subset _ _))

/-- If every input in a region incurs simultaneous slack, subtract that
guaranteed slack from the certified augmented score bound. -/
theorem subtract_joint_slack {score slack upper lower : ℝ}
    (hu : score + slack ≤ upper) (hl : lower ≤ slack) :
    score ≤ upper - lower := by linarith

#print axioms joint_relu_support
#print axioms subtract_joint_slack
#print axioms relu_envelope
#print axioms weighted_cuts
#print axioms conditional_probe
#print axioms conditional_margin
#print axioms relu_line
#print axioms coefficient_rounding
#print axioms native_truncation
#print axioms native_ceiling
#print axioms dot_rounding
#print axioms relu_dual_transfer
#print axioms cover_split
#print axioms BoundTree.sound
end VisionVerification
