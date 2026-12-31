# Lean 4 verification for `holoneuralese`

Kernel-only Lean 4 model contribution (182-theorem suite snapshot) for the algebraic core of this repository.
Mirror/audit: https://github.com/song-nguyet/neuralese-lean-verify

## Run
```sh
cd lean
lake build
```

No `sorry`, no custom axiom, no native evaluation axiom; expected axioms are only `propext`, `Classical.choice`, `Quot.sound`.

## Key theorem names
conv4_delta_left, conv4_delta_right, conv4_comm, shift4_inv_convolve, shift4_unbind_roundtrip, shift4_unbind_other_side, shift4_isometry, shift4_bind_injective, unbind_exact_abstract, unbind_injective_abstract

## Scope
Reduced algebraic model; not a proof of equivalence to the full implementation or empirical claims. See AUDIT.md in neuralese-lean-verify.
