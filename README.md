# MTCTC OpenEvolve — first manipulation experiment

## Scope

This first experiment evolves two parts of the existing `manipulate_cube()`
pipeline without rewriting its 14-step sequence:

1. bounded motion parameters (grasp offset, approach/lift heights, transit
   clearance, movement/gripper steps and wait durations);
2. selection among grasp orientations that are IK-feasible at both endpoints.

The candidate code is isolated in `manipulation_program.py`. It receives no
`env`, cube metadata, simulator state, cube positions, or RGB frames. Its
orientation chooser receives only IK feasibility flags and numeric residuals.

## Important limitation

`diagnose_full_stacking.py` is an oracle-assisted diagnostic, not the final
RGB-only MTCTC agent. It uses ground-truth cube positions and yaw to construct
diagnostic pick targets and measure results. Those values are not passed to
the evolved candidate functions, but the diagnostic itself still uses them.
This experiment measures low-level manipulation robustness; it does NOT yet
produce a deployable RGB-only MTCTC policy.

Placement thresholds remain fixed outside the evolve block.

## Install

Extract these files into the project root, next to `diagnose_full_stacking.py`.
Do not overwrite your existing `config.yaml` or `.env`.

## 1. Install the integration hook

```powershell
python install_manipulation_evolution.py
```

The installer creates `diagnose_full_stacking.py.before_openevolve.bak`.
It adds the bounded-parameter loader and connects the evolved orientation
chooser. To undo the integration, restore the backup.

## 2. Run the untouched baseline

```powershell
python diagnose_full_stacking.py --seed 7 --max-cubes-per-color 2
```

The candidate hook is inactive unless `MTCTC_EVOLVED_POLICY` is set.

## 3. Run the candidate evaluator manually

```powershell
python evaluate_manipulation.py manipulation_program.py
```

This runs five episodes: seeds 0, 1, 2, 7, and 42. Each episode places two
cubes per color. It may take several minutes.

## 4. Run OpenEvolve

Make sure `GROQ_API_KEY` is available in the active PowerShell session, then:

```powershell
.\run_manipulation_evolution.ps1
```

Or directly:

```powershell
openevolve-run manipulation_program.py evaluate_manipulation.py `
  --config manipulation_config.yaml `
  --iterations 10 `
  --output openevolve_manipulation_output
```

Results, candidates, logs and checkpoints are written to
`openevolve_manipulation_output`.

## 5. Validate before deployment

Do not automatically replace the benchmark controller. Re-evaluate the best
candidate on these five seeds, then on additional unseen seeds. Only transfer
proven changes into the RGB-only agent.

## Fitness

`combined_score` =
- 65% mean fraction of requested placements completed;
- 30% fraction of seeds with complete, geometrically valid episodes;
- 5% fraction of seeds passing the final geometry check.

A seed counts as complete only if the diagnostic reports all requested
placements successful, zero failures, no remaining cubes, and a passing
final geometry check.
