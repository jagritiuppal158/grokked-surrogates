# Pre-registration v1 — pending development pilot

**Status: NOT FROZEN.** Create this version after the five-equation development pilot and before any test-equation SR run.

Copy the approved v0, then add only pilot-informed global decisions:

- Selected activation, learning rate, weight decay and initialization scale under the pre-registered go rule.
- Oracle-derived query budget M, chosen only on the five development equations and then held fixed.
- Frozen PySR operators, `niterations`, populations, population size, maxsize, parsimony, loss, constraints and timeout.
- Final grokking thresholds and matching-window decisions, including sensitivity windows.
- Hashes for the selected configuration files, equation selection and source registry.
- Dated change log, team approvals, and commit/tag identifier.

Do not inspect test-equation SR outcomes or locked test/extrapolation metrics while preparing v1.
