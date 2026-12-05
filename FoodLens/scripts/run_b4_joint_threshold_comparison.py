"""Re-score saved B4 checkpoints with the same 0.05..0.90 validation F1 scan."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "b4_base": "checkpoints/b4_nutrition5k_student/best.pt",
    "b4_global_scale": "checkpoints/b4_nutrition5k_student_global_scale/best.pt",
    "b4_classweighted_l1": "checkpoints/b4_nutrition5k_student_pos_weight_raw/best.pt",
    "b4_classweighted_l2": "checkpoints/b4_nutrition5k_student_pos_weight_cls2/best.pt",
    "b4_classweighted_l4": "checkpoints/b4_nutrition5k_student_pos_weight_cls4/best.pt",
    "b4_mass_aware": "checkpoints/b4_nutrition5k_mass_aware/best.pt",
    "b4_joint": "checkpoints/b4_nutrition5k_joint/best.pt",
}
OUT = ROOT / "outputs/b4_joint_uniform_thresholds"


def main():
    for label, relative_checkpoint in CASES.items():
        checkpoint = ROOT / relative_checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        command = [sys.executable, str(ROOT / "scripts/analyze_b4_validation.py"),
                   "--checkpoint", str(checkpoint), "--label", label,
                   "--output-dir", str(OUT)]
        print(f"Running {label} with threshold grid 0.05..0.90 step 0.025", flush=True)
        subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print(f"Completed. Per-model summaries and predictions: {OUT}")


if __name__ == "__main__":
    main()
