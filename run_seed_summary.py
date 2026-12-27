
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def extract(pattern: str, text: str, default: str = "N/A") -> str:
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else default


def summarize(seed: int, output: str) -> str:
    lines = []

    success = extract(r"success:\s*(True|False)", output)
    completed = extract(r"completed[=:]\s*(\d+)", output)
    attempted = extract(r"attempted[=:]\s*(\d+)", output)

    lines.append(f"SEED {seed}: {'PASS' if success == 'True' else 'FAIL/UNKNOWN'}")
    lines.append(f"  Completed: {completed}/{attempted}")

    patterns = {
        "assignment": r"(?:assignment|expected_assignment)[:=]\s*(\{[^}\n]+\})",
        "failures": r"failures[:=]\s*(\[[^\n]*\])",
        "verification": r"verification_failures[:=]\s*(\[[^\n]*\])",
        "geometry": r"geometry_rejections[:=]\s*(\[[^\n]*\])",
        "abort": r"abort(?:ed|_reason)[:=]\s*([^\n]+)",
        "IK error": r"(?:position_error|best_position_error)[:=]\s*([0-9.eE+-]+)",
        "orientation error": r"(?:orientation_error|best_orientation_error)[:=]\s*([0-9.eE+-]+)",
    }

    for label, pattern in patterns.items():
        value = extract(pattern, output)
        if value != "N/A" and value not in ("[]", "False", "None"):
            lines.append(f"  {label}: {value}")

    # Keep the most relevant error messages.
    keywords = (
        "IK failed",
        "IK unreachable",
        "grasp failed",
        "place failed",
        "support check",
        "tower extension",
        "aborted",
        "WARNING",
        "ERROR",
    )

    important = []
    for line in output.splitlines():
        if any(word.lower() in line.lower() for word in keywords):
            cleaned = line.strip()
            if cleaned and cleaned not in important:
                important.append(cleaned)

    if important:
        lines.append("  Important messages:")
        for line in important[:5]:
            lines.append(f"    - {line[:250]}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=9)
    parser.add_argument("--max-cubes-per-color", type=int, default=2)
    parser.add_argument("--output-dir", default="seed_reports")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    for seed in range(args.start, args.end + 1):
        print(f"\nRunning seed {seed}...", flush=True)

        command = [
            sys.executable,
            "run_mtctc.py",
            "--seed", str(seed),
            "--max-cubes-per-color", str(args.max_cubes_per_color),
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        full_output = result.stdout + "\n" + result.stderr

        log_path = output_dir / f"seed_{seed}.txt"
        log_path.write_text(full_output, encoding="utf-8")

        summary = summarize(seed, full_output)
        summaries.append(summary)

        print(summary)
        print(f"  Full log: {log_path}")

    report = "\n\n".join(summaries)
    report_path = output_dir / "SUMMARY.txt"
    report_path.write_text(report, encoding="utf-8")

    print("\n" + "=" * 60)
    print("ALL SEEDS FINISHED")
    print(f"Compact report: {report_path}")
    print(f"Full logs: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
