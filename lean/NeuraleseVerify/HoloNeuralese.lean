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

end Neuralese.Holo
