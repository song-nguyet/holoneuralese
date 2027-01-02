import NeuraleseVerify.Basic

/-!
# HoloNeuralese — unitary Fourier-torus binding/unbinding algebra

Formal cores of `holoneuralese`:
* circular convolution (`bind`) on `C_4` with an exact unitary element (shift),
  proving zero-self-noise unbinding and exact isometry;
* an abstract convolution-algebra proof that any invertible role vector gives
  exact unbinding, for arbitrary dimension;
* the 2x2 rational rotation group, proving unitary (orthogonal) norm
  preservation and closure of `c^2 + s^2 = 1`.
-/

namespace Neuralese.Holo

/-- Element of the rational group convolution algebra of `C_4`. -/
structure Vec4 where
  a0 : Rat
  a1 : Rat
  a2 : Rat
  a3 : Rat
  deriving DecidableEq, Repr

def delta4 : Vec4 := ⟨1, 0, 0, 0⟩
def shift4 : Vec4 := ⟨0, 1, 0, 0⟩
def shift4Inv : Vec4 := ⟨0, 0, 0, 1⟩

/-- Circular convolution `(u * v)_k = Σ_i u_i v_{k-i mod 4}`. -/
def conv4 (u v : Vec4) : Vec4 :=
  ⟨u.a0*v.a0 + u.a1*v.a3 + u.a2*v.a2 + u.a3*v.a1,
   u.a0*v.a1 + u.a1*v.a0 + u.a2*v.a3 + u.a3*v.a2,
   u.a0*v.a2 + u.a1*v.a1 + u.a2*v.a0 + u.a3*v.a3,
   u.a0*v.a3 + u.a1*v.a2 + u.a2*v.a1 + u.a3*v.a0⟩

def normSq4 (u : Vec4) : Rat := u.a0^2 + u.a1^2 + u.a2^2 + u.a3^2

theorem conv4_delta_left (u : Vec4) : conv4 delta4 u = u := by
  cases u; simp [conv4, delta4]; grind

theorem conv4_delta_right (u : Vec4) : conv4 u delta4 = u := by
  cases u; simp [conv4, delta4]; grind

theorem conv4_comm (u v : Vec4) : conv4 u v = conv4 v u := by
  cases u; cases v; simp [conv4]; grind


theorem conv4_assoc (u v w : Vec4) : conv4 (conv4 u v) w = conv4 u (conv4 v w) := by
  cases u; cases v; cases w; simp [conv4] <;> grind

theorem shift4_inv_convolve : conv4 shift4 shift4Inv = delta4 := by
  simp [conv4, shift4, shift4Inv, delta4]
  grind

theorem shift4_unbind_roundtrip (x : Vec4) :
    conv4 shift4 (conv4 shift4Inv x) = x := by
  cases x; simp [conv4, shift4, shift4Inv]; grind

theorem shift4_unbind_other_side (x : Vec4) :
    conv4 shift4Inv (conv4 shift4 x) = x := by
  cases x; simp [conv4, shift4, shift4Inv]; grind

/-- Unitary convolution binding is an exact isometry on `C_4`. -/
theorem shift4_isometry (x : Vec4) :
    normSq4 (conv4 shift4 x) = normSq4 x := by
  cases x; simp [normSq4, conv4, shift4]; grind

/-- Unitary binding is injective: `u * x = u * y → x = y`. -/
theorem shift4_bind_injective {x y : Vec4} (h : conv4 shift4 x = conv4 shift4 y) :
    x = y := by
  have hx := shift4_unbind_other_side x
  have hy := shift4_unbind_other_side y
  rw [← hx, ← hy, h]

/-- Abstract exact unbinding in any associative convolution algebra. -/
theorem unbind_exact_abstract {α : Type} (op : α → α → α) (delta : α)
    (hassoc : ∀ a b c, op a (op b c) = op (op a b) c)
    (hleft : ∀ x, op delta x = x)
    (u uinv : α) (hinv : op u uinv = delta) (x : α) :
    op u (op uinv x) = x := by
  rw [hassoc, hinv, hleft]

/-- Any left-inverse role vector yields injective (noise-free) unbinding. -/
theorem unbind_injective_abstract {α : Type} (op : α → α → α) (delta : α)
    (hassoc : ∀ a b c, op a (op b c) = op (op a b) c)
    (hleft : ∀ x, op delta x = x)
    (u uinv : α) (_hinv : op u uinv = delta) (hinv' : op uinv u = delta) {x y : α}
    (h : op u x = op u y) : x = y := by
  calc x = op delta x := (hleft x).symm
    _ = op (op uinv u) x := by rw [hinv']
    _ = op uinv (op u x) := (hassoc uinv u x).symm
    _ = op uinv (op u y) := by rw [h]
    _ = op (op uinv u) y := hassoc uinv u y
    _ = op delta y := by rw [hinv']
    _ = y := hleft y

/-- 2x2 rational rotation (unitary Fourier torus / Givens rotation). -/
def rot (c s x y : Rat) : Rat × Rat := (c * x - s * y, s * x + c * y)

theorem rot_norm (c s x y : Rat) (h : c^2 + s^2 = 1) :
    let r := rot c s x y
    r.1^2 + r.2^2 = x^2 + y^2 := by
  simp [rot]
  grind

theorem rot_inv (c s x y : Rat) (h : c^2 + s^2 = 1) :
    rot c (-s) (rot c s x y).1 (rot c s x y).2 = (x, y) := by
  simp [rot]
  constructor <;> grind

theorem rot_comp (c1 s1 c2 s2 x y : Rat) :
    rot (c1*c2 - s1*s2) (s1*c2 + c1*s2) x y =
      rot c1 s1 (rot c2 s2 x y).1 (rot c2 s2 x y).2 := by
  simp [rot]
  constructor <;> grind

theorem rot_comp_norm (c1 s1 c2 s2 : Rat)
    (h1 : c1^2 + s1^2 = 1) (h2 : c2^2 + s2^2 = 1) :
    (c1*c2 - s1*s2)^2 + (s1*c2 + c1*s2)^2 = 1 := by
  grind

/-- Rotate left by splitting at `offset`; offsets at or beyond the length are
identity shifts. The empty list is also fixed. -/
def shiftList (offset : Nat) (values : List Rat) : List Rat :=
  values.drop offset ++ values.take offset

/-- Squared Euclidean norm of an arbitrary rational list. -/
def normSqList : List Rat → Rat
  | [] => 0
  | value :: rest => value^2 + normSqList rest

private theorem shiftList_split (front suffix : List Rat) :
    shiftList front.length (front ++ suffix) = suffix ++ front := by
  have parts : (front ++ suffix).take front.length = front ∧
      (front ++ suffix).drop front.length = suffix := by
    induction front with
    | nil => exact ⟨rfl, rfl⟩
    | cons value front ih =>
      change value :: (front ++ suffix).take front.length = value :: front ∧
        (front ++ suffix).drop front.length = suffix
      exact ⟨congrArg (List.cons value) ih.1, ih.2⟩
  simp only [shiftList, parts.1, parts.2]

private theorem normSqList_append (left right : List Rat) :
    normSqList (left ++ right) = normSqList left + normSqList right := by
  induction left with
  | nil => simp [normSqList] <;> grind
  | cons value rest ih =>
    simp only [List.cons_append, normSqList, ih]
    grind

theorem shiftList_length (offset : Nat) (values : List Rat) :
    (shiftList offset values).length = values.length := by
  calc
    (shiftList offset values).length =
        (values.take offset ++ values.drop offset).length := by
      simp only [shiftList, List.length_append, Nat.add_comm]
    _ = values.length := congrArg List.length (List.take_append_drop offset values)

/-- The complementary shift undoes the rotation for every list length. -/
theorem shiftList_roundtrip (offset : Nat) (values : List Rat) :
    shiftList (values.length - offset) (shiftList offset values) = values := by
  have swapped := shiftList_split (values.drop offset) (values.take offset)
  rw [List.length_drop] at swapped
  exact swapped.trans (List.take_append_drop offset values)

theorem shiftList_isometry (offset : Nat) (values : List Rat) :
    normSqList (shiftList offset values) = normSqList values := by
  calc
    normSqList (shiftList offset values) =
        normSqList (values.take offset ++ values.drop offset) := by
      simp only [shiftList, normSqList_append, Rat.add_comm]
    _ = normSqList values := congrArg normSqList (List.take_append_drop offset values)

def Vec4.toList (vector : Vec4) : List Rat :=
  [vector.a0, vector.a1, vector.a2, vector.a3]

/-- The length-four public shift agrees with the existing convolution model. -/
theorem shift4_agrees_with_list (vector : Vec4) :
    (conv4 shift4 vector).toList = shiftList 3 vector.toList := by
  cases vector
  simp [Vec4.toList, shiftList, conv4, shift4] <;> grind

theorem shift4Inv_agrees_with_list (vector : Vec4) :
    (conv4 shift4Inv vector).toList = shiftList 1 vector.toList := by
  cases vector
  simp [Vec4.toList, shiftList, conv4, shift4Inv] <;> grind

/-- A fixed split shift is injective, even on lists of different lengths. -/
theorem shiftList_injective (offset : Nat) {left right : List Rat}
    (h : shiftList offset left = shiftList offset right) : left = right := by
  have hlen : left.length = right.length := by
    simpa only [shiftList_length] using congrArg List.length h
  calc
    left = shiftList (left.length - offset) (shiftList offset left) :=
      (shiftList_roundtrip offset left).symm
    _ = shiftList (right.length - offset) (shiftList offset right) := by rw [hlen, h]
    _ = right := shiftList_roundtrip offset right

/-- The list norm is the existing four-coordinate norm on `Vec4`. -/
theorem normSqList_toList (vector : Vec4) :
    normSqList vector.toList = normSq4 vector := by
  cases vector
  simp [Vec4.toList, normSqList, normSq4] <;> grind

/-- The rational 2-D rotation preserves the Euclidean inner product. -/
theorem rot_inner (c s x1 y1 x2 y2 : Rat) (h : c^2 + s^2 = 1) :
    (c*x1 - s*y1)*(c*x2 - s*y2) + (s*x1 + c*y1)*(s*x2 + c*y2) =
      x1*x2 + y1*y2 := by
  grind

theorem rot_identity (x y : Rat) : rot 1 0 x y = (x, y) := by
  simp [rot]
  constructor <;> grind

def rotDet (c s : Rat) : Rat := c*c - (-s)*s

theorem rot_det_one (c s : Rat) (h : c^2 + s^2 = 1) : rotDet c s = 1 := by
  unfold rotDet; grind

theorem rot_scale (c s t x y : Rat) :
    rot c s (t*x) (t*y) = (t * (rot c s x y).1, t * (rot c s x y).2) := by
  simp [rot]
  constructor <;> grind

def zero4 : Vec4 := ⟨0, 0, 0, 0⟩

def scale4 (c : Rat) (u : Vec4) : Vec4 := ⟨c*u.a0, c*u.a1, c*u.a2, c*u.a3⟩

theorem conv4_zero_left (u : Vec4) : conv4 zero4 u = zero4 := by
  cases u; simp [conv4, zero4]; grind

theorem conv4_zero_right (u : Vec4) : conv4 u zero4 = zero4 := by
  cases u; simp [conv4, zero4]; grind

theorem conv4_scale_left (c : Rat) (u v : Vec4) :
    conv4 (scale4 c u) v = scale4 c (conv4 u v) := by
  cases u; cases v; simp [conv4, scale4]; grind

theorem conv4_scale_right (c : Rat) (u v : Vec4) :
    conv4 u (scale4 c v) = scale4 c (conv4 u v) := by
  cases u; cases v; simp [conv4, scale4]; grind

theorem normSq4_nonneg (u : Vec4) : 0 ≤ normSq4 u := by
  cases u with
  | mk a0 a1 a2 a3 =>
    simp [normSq4]
    have h0 := rat_sq_nonneg a0
    have h1 := rat_sq_nonneg a1
    have h2 := rat_sq_nonneg a2
    have h3 := rat_sq_nonneg a3
    grind

end Neuralese.Holo
