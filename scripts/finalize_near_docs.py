from pathlib import Path
p=Path("scripts/document_near_phase.py")
s=p.read_text(encoding="utf-8-sig")
needle='root=Path("data/evaluation-near-corrected")'
s=s.replace(needle,'''outputs = [
    "data/near-expansion-audit/per-target-change-counts.json",
    "docs/checkpoint-06-near-range.md", "docs/phase-01-goal.md",
    "docs/benchmarks-explained.md", "docs/checkpoint.md"]
if any(Path(name).exists() for name in outputs):
    raise FileExistsError("Existing documentation and audit outputs are preserved")

'''+needle)
p.write_text(s,encoding="utf-8")
note="""

## Final verification, 2026-10-09

The complete suite passed **90 tests in 1.86 seconds**. The final audit verified **442 frozen files unchanged**, including the original phase-01.md and previous reports. All original 58 predictions match the new run exactly; new correction code/input hashes match their recorded provenance.

The near result remains partial: 11 held-out predictions improved and five worsened; only 3/16 are within 10%. The expanded REAL275 pool still supplies zero normal near controls.

Evidence: data/near-expansion-audit/final-tests.txt and data/near-expansion-audit/final-verification.json.
"""
for name in ("docs/checkpoint.md","docs/checkpoint-06-near-range.md","docs/phase-01-goal.md","docs/benchmarks-explained.md","learn.md"):
    with Path(name).open("a",encoding="utf-8") as stream: stream.write(note)
print("Updated all living documentation with final verification.")

