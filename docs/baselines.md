# Baselines and controls — draft

Freeze these definitions in pre-registration v0 before any training, as required by the team guide.

- **P0:** symbolic regression on raw real training observations only.
- **P1:** symbolic regression on surrogate-generated observations (condition/checkpoint details must follow the team's final experimental design).
- **Oracle:** same symbolic-regression procedure on clean true-equation outputs at the matched query inputs; diagnostic upper bound, not a deployable condition.
- **Control:** one-knob initialization control (guide specifies α=1.0); other settings remain matched.

All conditions must use the same frozen PySR settings and paired seeds/data/query arrays where the guide requires them. Exact checkpoint labels, query budget M, N grid, PySR budget and SESOI remain open decisions and must be frozen after pilot, before main runs. This file is a scaffold, not evidence that baselines have been run.
