"""Run the whole pipeline in order and save each step's printed output to results/<step>.txt.

Needs the four parquet files in DATA/ (run convert_data.py once first).
"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["check_data", "check_faults", "fit_pca", "limits", "evaluate",
         "classify", "stream_demo", "make_figures"]

Path("results").mkdir(exist_ok=True)
for step in STEPS:
    print(f"Running {step}.py ...", flush=True)
    t0 = time.time()
    out = subprocess.run([sys.executable, f"{step}.py"], capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr)
        sys.exit(f"{step}.py failed")
    Path("results", f"{step}.txt").write_text(out.stdout, encoding="utf-8")
    print(f"  done in {time.time() - t0:.0f} s")
print("All steps finished. Outputs are in results/ and figures/.")
