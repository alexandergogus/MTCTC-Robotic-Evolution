# MTCTC manipulation evolution

Preserve the two public function signatures in `manipulation_program.py`.

The evaluator runs `diagnose_full_stacking.py` on seeds 0, 1, 2, 7, and 42,
placing two cubes of each color per episode.

Allowed improvements:
- bounded motion parameters returned by `get_motion_parameters()`;
- ranking of grasp-orientation candidates in `choose_grasp_orientation()`.

The chooser receives only IK feasibility flags and numeric position/orientation
residuals. It must return the original candidate index, and that candidate
must be feasible at both endpoints.

Do not alter evaluator thresholds or game the fitness. Prefer robust performance
across seeds rather than optimizing one seed.
