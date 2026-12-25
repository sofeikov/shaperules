import Lake
open Lake DSL

package «shaperules-proofs» where
  -- Mathlib-free: pure Init/Std so builds finish in seconds.

@[default_target]
lean_lib «ShaperulesProofs» where
  roots := #[`ShaperulesProofs]

@[default_target]
lean_exe «shaperules_bounds» where
  root := `Main
