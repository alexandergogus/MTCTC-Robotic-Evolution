
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def load_data(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def find_values(obj, wanted, result):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.lower() in wanted:
                result[key] = value
            find_values(value, wanted, result)
    elif isinstance(obj, list):
        for item in obj:
            find_values(item, wanted, result)


def compact(value, limit=350):
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "..."


def summarize(seed, path):
    lines = [f"===== MTCTC SEED {seed} ====="]

    data = load_data(path)

    if data is not None:
        wanted = {
            "success", "inventory_ok", "color_complete",
            "assignment_ok", "correct_tables",
            "horizontal_alignment_ok", "vertical_alignment_ok",
            "upright_ok", "stable", "attempted", "completed",
            "aborted", "abort_reason", "failures",
            "verification_failures", "geometry_rejections",
            "observation_warnings", "assignment",
            "count_matrix", "max_xy_error", "max_tilt_deg",
            "stack_height_error", "sim_steps", "moves",
        }

        found = {}
        find_values(data, wanted, found)

        for key, value in found.items():
            lines.append(f"{key}: {compact(value)}")

        return lines

    text = path.read_text(encoding="utf-8", errors="replace")

    patterns = [
        r".*(?:inventory|count matrix|assignment).*",
        r".*(?:attempted|completed|not_completed).*",
        r".*(?:failure|failed|aborted|abort reason).*",
        r".*(?:IK|position residual|orientation residual).*",
        r".*(?:geometry rejection|support margin|tower top).*",
        r".*(?:horizontal_alignment|vertical_alignment|upright|stable).*",
        r".*(?:max_xy_error|max_tilt|stack_height_error).*",
        r".*(?:contact diagnostics|left=.*right=.*both=.*).*",
        r".*(?:sim_steps|moves).*",
    ]

    selected = []

    for line in text.splitlines():
        if any(re.search(p, line, re.IGNORECASE) for p in patterns):
            line = line.strip()
            if line and line not in selected:
                selected.append(line)

    lines.extend(selected[:30])

    if len(selected) > 30:
        lines.append(
            f"... {len(selected) - 30} additional lines omitted"
        )

    if not selected:
        lines.append("WARNING: No matching diagnostic lines found.")

    return lines


def main():
    parser = argparse.ArgumentParser(
        description="Summarize multiple MTCTC seed logs."
    )
    parser.add_argument(
        "--logs",
        nargs="+",
        required=True,
        help="Log files in SEED:FILENAME format."
    )
    args = parser.parse_args()

    reports = []

    for item in args.logs:
        try:
            seed, filename = item.split(":", 1)
            path = Path(filename)

            if not path.exists():
                reports.append(
                    f"===== SEED {seed}: LOG NOT FOUND ====="
                )
                continue

            reports.extend(summarize(int(seed), path))
            reports.append("")

        except Exception as error:
            reports.append(f"ERROR processing {item}: {error}")

    print("\n" + "\n".join(reports))
    print("=" * 50)


if __name__ == "__main__":
    main()
