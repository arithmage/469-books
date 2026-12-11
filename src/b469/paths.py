"""Where every file of the project lives."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
READ = ROOT / "library" / "read.json"
WRITTEN = ROOT / "library" / "written.json"
CURVE = ROOT / "results" / "reading" / "curve.jsonl"
RUNS = ROOT / "results" / "runs" / "runs.jsonl"
SUMMARY = ROOT / "results" / "SUMMARY.md"
CALC_TEST = ROOT / "results" / "calculator" / "test.json"
CALC_CANDIDATES = ROOT / "results" / "calculator" / "candidates.jsonl"
SEARCH_FORWARD = ROOT / "results" / "search" / "forward.json"
SEARCH_EDITS = ROOT / "results" / "search" / "edits.json"
SEARCH_PIECES = ROOT / "results" / "search" / "pieces.json"
ASSEMBLY = ROOT / "results" / "assembly" / "assembly.json"
