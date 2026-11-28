"""Every step is deterministic: `b469 rebuild` must reproduce the files byte for byte."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ["library/read.json", "library/written.json",
           "results/reading/curve.jsonl", "results/SUMMARY.md"]


def test_rebuild_reproduces_committed_results(tmp_path):
    for name in ("src", "data", "library", "results"):
        shutil.copytree(ROOT / name, tmp_path / name)
    env = {"PYTHONPATH": str(tmp_path / "src"), "PATH": ""}
    subprocess.run([sys.executable, "-m", "b469", "rebuild"], cwd=tmp_path, env=env, check=True)
    for rel in OUTPUTS:
        assert (tmp_path / rel).read_bytes() == (ROOT / rel).read_bytes(), rel


def test_read_list_matches_hellgate():
    import json
    from b469 import corpus
    read = json.loads((ROOT / "library/read.json").read_text())
    for book, src in zip(read, corpus.hellgate()):
        assert book["title"] == src["title"] and book["text"] == src["text"]
