from __future__ import annotations

import argparse
from pathlib import Path
import shutil

NL = chr(10)
IMPORTS_TO_ADD = "import importlib.util" + NL + "import os" + NL
HOOK_MARKER = "MTCTC_EVOLUTION_HOOK_V1"
HOOK = '\n# MTCTC_EVOLUTION_HOOK_V1\n_EVOLVED_POLICY = None\n\n_EVOLVABLE_PARAMETER_BOUNDS = {\n    "GRASP_Z_OFFSET": (-0.022, -0.012, "float"),\n    "APPROACH_HEIGHT": (0.08, 0.16, "float"),\n    "LIFT_HEIGHT": (0.12, 0.18, "float"),\n    "MIN_TRANSIT_HEIGHT": (0.46, 0.55, "float"),\n    "TRANSIT_CLEARANCE": (0.005, 0.04, "float"),\n    "TRANSIT_RETRY_STEP": (0.01, 0.04, "float"),\n    "MOVE_STEPS": (300, 600, "int"),\n    "GRIPPER_STEPS": (150, 240, "int"),\n    "GRASP_WAIT_STEPS": (50, 200, "int"),\n    "RELEASE_WAIT_STEPS": (150, 350, "int"),\n    "STABILITY_WAIT_STEPS": (150, 350, "int"),\n}\n\n\ndef _load_evolved_policy():\n    policy_path = os.environ.get("MTCTC_EVOLVED_POLICY")\n    if not policy_path:\n        return None\n\n    policy_path = os.path.abspath(policy_path)\n    spec = importlib.util.spec_from_file_location(\n        "mtctc_evolved_manipulation_policy", policy_path\n    )\n    if spec is None or spec.loader is None:\n        raise RuntimeError(f"Cannot load evolved policy: {policy_path}")\n\n    module = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(module)\n\n    if not callable(getattr(module, "get_motion_parameters", None)):\n        raise RuntimeError("Candidate must define get_motion_parameters().")\n    if not callable(getattr(module, "choose_grasp_orientation", None)):\n        raise RuntimeError("Candidate must define choose_grasp_orientation().")\n\n    parameters = module.get_motion_parameters()\n    if not isinstance(parameters, dict):\n        raise TypeError("get_motion_parameters() must return a dictionary.")\n\n    for name, value in parameters.items():\n        if name not in _EVOLVABLE_PARAMETER_BOUNDS:\n            raise ValueError(f"Parameter is not evolvable: {name}")\n        low, high, kind = _EVOLVABLE_PARAMETER_BOUNDS[name]\n        if isinstance(value, bool) or not isinstance(value, (int, float)):\n            raise TypeError(f"{name} must be numeric.")\n        value = float(value)\n        if not (low <= value <= high):\n            raise ValueError(\n                f"{name}={value} is outside allowed range [{low}, {high}]."\n            )\n        globals()[name] = int(round(value)) if kind == "int" else value\n\n    print("[OpenEvolve] Loaded candidate:", policy_path)\n    print("[OpenEvolve] Applied parameters:", parameters)\n    return module\n\n\n_EVOLVED_POLICY = _load_evolved_policy()\n'
SELECTOR = 'def select_grasp_orientation(\n    env,\n    source_approach,\n    destination_transit,\n    grasp_orientations,\n):\n    """\n    Select an orientation feasible at both endpoints.\n    The evolved policy receives only IK flags and numeric residuals.\n    """\n    print("\\n[ORIENTATION SELECTION: SOURCE + DESTINATION]")\n\n    base = env._base\n    source_results = []\n    destination_results = []\n\n    for index, orientation in enumerate(grasp_orientations):\n        source_result = base.diagnose_ik(\n            env, source_approach, orientation_wxyz=orientation\n        )\n        destination_result = base.diagnose_ik(\n            env, destination_transit, orientation_wxyz=orientation\n        )\n        source_results.append(source_result)\n        destination_results.append(destination_result)\n\n        print(\n            f"\\nCandidate {index + 1}/{len(grasp_orientations)}:"\n            f"\\n  Source IK:         {bool(source_result[\'ik_found\'])}"\n            f"\\n  Destination IK:    {bool(destination_result[\'ik_found\'])}"\n            f"\\n  Source error:      {float(source_result[\'position_error\']):.5f} m"\n            f"\\n  Destination error: {float(destination_result[\'position_error\']):.5f} m"\n        )\n\n    feasible_indices = [\n        i for i, (src, dst) in enumerate(zip(source_results, destination_results))\n        if bool(src["ik_found"]) and bool(dst["ik_found"])\n    ]\n    if not feasible_indices:\n        print("\\nERROR: No orientation is reachable at both endpoints.")\n        return None\n\n    if _EVOLVED_POLICY is None:\n        selected_index = min(\n            feasible_indices,\n            key=lambda i: (\n                float(source_results[i]["position_error"])\n                + float(destination_results[i]["position_error"])\n            ),\n        )\n    else:\n        def orientation_error(result):\n            value = result.get("orientation_error_deg")\n            return 180.0 if value is None else float(value)\n\n        selected_index = _EVOLVED_POLICY.choose_grasp_orientation(\n            source_found=[bool(x["ik_found"]) for x in source_results],\n            destination_found=[bool(x["ik_found"]) for x in destination_results],\n            source_position_errors=[float(x["position_error"]) for x in source_results],\n            destination_position_errors=[float(x["position_error"]) for x in destination_results],\n            source_orientation_errors=[orientation_error(x) for x in source_results],\n            destination_orientation_errors=[orientation_error(x) for x in destination_results],\n        )\n        if (\n            isinstance(selected_index, bool)\n            or not isinstance(selected_index, int)\n            or selected_index not in feasible_indices\n        ):\n            print("[OpenEvolve] Candidate selected an invalid/infeasible index:", repr(selected_index))\n            return None\n\n    combined_error = (\n        float(source_results[selected_index]["position_error"])\n        + float(destination_results[selected_index]["position_error"])\n    )\n    print(f"\\nSelected candidate: {selected_index + 1}/{len(grasp_orientations)}")\n    print(f"Combined position residual: {combined_error:.5f} m")\n    if _EVOLVED_POLICY is not None:\n        print("[OpenEvolve] Evolved orientation policy was used.")\n    return grasp_orientations[selected_index]\n\n\n'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="diagnose_full_stacking.py")
    args = parser.parse_args()
    target = Path(args.file).resolve()
    if not target.is_file():
        raise SystemExit(f"File not found: {target}")

    source = target.read_text(encoding="utf-8")
    if HOOK_MARKER in source:
        print("Already patched:", target)
        return

    if "import argparse" + NL not in source:
        raise SystemExit("Could not find import argparse anchor.")
    color_anchor = 'COLOR_ORDER = ["red", "green", "blue"]'
    if color_anchor not in source:
        raise SystemExit("Could not find COLOR_ORDER anchor.")
    start_marker = "def select_grasp_orientation("
    end_marker = "# ============================================================" + NL + "# ADAPTIVE TRANSIT"
    if start_marker not in source or end_marker not in source:
        raise SystemExit("Could not find orientation-selection section boundaries.")

    backup = target.with_suffix(target.suffix + ".before_openevolve.bak")
    shutil.copy2(target, backup)

    source = source.replace("import argparse" + NL, "import argparse" + NL + IMPORTS_TO_ADD, 1)
    source = source.replace(color_anchor, color_anchor + NL + NL + HOOK, 1)
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    source = source[:start] + SELECTOR + source[end:]
    target.write_text(source, encoding="utf-8")

    print("Patched:", target)
    print("Backup:", backup)

if __name__ == "__main__":
    main()
