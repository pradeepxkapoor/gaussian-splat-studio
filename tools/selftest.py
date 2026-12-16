"""Exercise the local CPU pipeline using only the base dependencies and bundled data."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    # Cleanup also needs a short path, independent of a deeply nested checkout.
    with tempfile.TemporaryDirectory(prefix="gs-") as work:
        checks = [
            ["gaussian-splat-studio/scripts/studio.py", "check"],
            ["start.py", "--current", "--out", str(Path(work) / "first shot")],
            ["tools/check_evidence.py"],
            ["tests/studio_workflow.py", "--source", "docs/sunseed.png"],
            ["tests/prepared_tool.py"],
            ["tests/local_agent.py"],
            ["tests/loop_job.py"],
            ["tests/subject_matching.py"],
            ["tests/review_page.py"],
            ["tests/repair_tool.py"],
            ["tests/smoke.py"],
        ]
        for i, args in enumerate(checks, 1):
            print(f"[{i}/{len(checks)}] {args[0]}", flush=True)
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT)
            if result.returncode:
                return result.returncode
    print("All local checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
