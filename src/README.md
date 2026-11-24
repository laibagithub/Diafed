# Source modules

The six requested modules now contain **actual code extracted from the supplied thesis notebooks**, with per-definition source comments. No training results or experimental logic were invented.

**Caution:** the notebooks still contain their original self-contained definitions and original Colab paths, and these modules are not yet imported by the notebooks. Many extracted functions reference notebook runtime globals (`DATA`, `meta`, `FEATURE_COLUMNS`, `BOUNDS`, etc.). Therefore, these files are a traceable **refactoring starting point**, not a claim that they can run independently. Avoid editing the original notebooks until regression tests confirm identical outputs. See `docs/SRC_FUNCTION_MAP.md` and `docs/REPRODUCIBILITY.md`.
