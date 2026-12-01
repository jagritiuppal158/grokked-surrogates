# Team decision log

Record every shared decision with date, decision, rationale, affected files/config hashes, and all three approvals. A blank approval is not consent.

| Date | Proposed decision | Rationale / evidence | A approval | B approval | C approval |
|---|---|---|---|---|---|
| 2026-11-29 | Pin SRSD source to `7d00b45d56250717ac08a256dc9f79b836d61027`; use the user-supplied archive hash recorded in provenance | Reproducible source and tier membership | Pending | Pending | Prepared |
| 2026-11-29 | Use 2–5 inputs, SymPy node count ≤25, source-function parity, ≤1% shell rejection, and within-tier formula deduplication | Outcome-blind eligibility; selected set is auditable | Pending | Pending | Prepared |
| 2026-11-29 | Freeze the seeded 5-dev/24-test equation draw (seed `20261129`; selection hash in `configs/research_data.yaml`) | Tier balance and no post-outcome replacement | Pending | Pending | Prepared |
| 2026-11-29 | Adopt guide's pilot/main N grids, replicate counts, noise levels, split sizes, SESOI and bootstrap settings | Directly follows team guide | Pending | Pending | Prepared |
| Pending | Select global network activation/LR/weight decay/init scale after pilot | Pilot decision rule in v0 | Pending | Pending | Pending |
| Pending | Freeze oracle query budget M from development equations only | Prevent test leakage | Pending | Pending | Pending |
| Pending | Freeze PySR settings, operators, ε and timeout | Person B validation on development equations | Pending | Pending | Pending |
| Pending | Approve preregistration v0, then v1 and analysis freeze | All-team approval required | Pending | Pending | Pending |
