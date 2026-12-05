"""COCO-caption BLEU-1..4, METEOR, ROUGE-L and CIDEr-D protocol."""
from __future__ import annotations

import os
import subprocess
import shutil
import tempfile
import threading
from pathlib import Path

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor as _Meteor
import pycocoevalcap.meteor.meteor as meteor_module
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


class _WorkingMeteor(_Meteor):
    """COCO-caption METEOR with JVM flags before -jar (required by Java 21)."""
    def __init__(self):
        source_dir = Path(meteor_module.__file__).parent
        # Some JVMs cannot load METEOR's model files when their cwd contains CJK characters.
        jar_dir = source_dir
        if not str(source_dir).isascii():
            preferred = os.environ.get("FOODLENS_METEOR_TEMP")
            candidates = [Path(preferred)] if preferred else [
                Path.home() / "AppData/Local/Temp/FoodLensEval", Path(tempfile.gettempdir()) / "FoodLensEval"]
            temp_root = next((candidate for candidate in candidates if str(candidate).isascii()), None)
            if temp_root is None:
                raise RuntimeError("METEOR on Windows needs an ASCII-only temporary path; set FOODLENS_METEOR_TEMP.")
            temp_root.mkdir(parents=True, exist_ok=True)
            jar_dir = temp_root / "meteor"
            shutil.copytree(source_dir, jar_dir, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        jar = jar_dir / "meteor-1.5.jar"
        self.meteor_cmd = [shutil.which("java"), "-Xmx2G", "-jar", str(jar),
                           "-", "-", "-stdio", "-l", "en", "-norm"]
        self.meteor_p = subprocess.Popen(self.meteor_cmd, cwd=jar_dir, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.lock = threading.Lock()


def configure_java(java_home: str | Path | None = None) -> None:
    """Prefer the optional project-local JRE; otherwise use Java already on PATH."""
    if java_home:
        candidate = Path(java_home)
        if not candidate.is_absolute():
            candidate = Path(__file__).resolve().parents[2] / candidate
        executable = candidate / "bin" / "java.exe"
        if executable.is_file():
            os.environ["JAVA_HOME"] = str(candidate)
            os.environ["PATH"] = str(candidate / "bin") + os.pathsep + os.environ.get("PATH", "")
    if shutil.which("java") is None:
        raise RuntimeError("COCO-caption evaluation requires Java (PTB tokenizer and METEOR). Run scripts/setup_java.ps1 or install Java 21+.")


def compute_caption_metrics(references: dict[str, list[str]], hypotheses: dict[str, str]) -> dict[str, float]:
    """Use identical COCO PTB tokenization and scorer implementations for every model."""
    configure_java(Path(__file__).resolve().parents[2] / "tools/jre")
    if set(references) != set(hypotheses):
        raise ValueError("References and hypotheses must have the same image IDs")
    if not references:
        raise ValueError("Cannot evaluate an empty caption set")
    gts = {str(key): [{"caption": caption} for caption in values] for key, values in references.items()}
    res = {str(key): [{"caption": value}] for key, value in hypotheses.items()}
    tokenizer = PTBTokenizer()
    gts, res = tokenizer.tokenize(gts), tokenizer.tokenize(res)
    bleu, _ = Bleu(4).compute_score(gts, res)
    meteor, _ = _WorkingMeteor().compute_score(gts, res)
    rouge_l, _ = Rouge().compute_score(gts, res)
    cider_d, _ = Cider().compute_score(gts, res)
    return {**{f"BLEU-{index + 1}": float(value) for index, value in enumerate(bleu)},
            "METEOR": float(meteor), "ROUGE-L": float(rouge_l), "CIDEr-D": float(cider_d)}
