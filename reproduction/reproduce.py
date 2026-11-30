"""Reproduce the checks, figures, data tables, and optionally the manuscript."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true", help="skip LaTeX compilation")
    parser.add_argument("--retime", action="store_true", help="refresh the timing data")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for script in ("verify.py", "general_pauli.py", "decoder_bound.py", "heavy_hex.py",
                   "heavy_hex_general_pauli.py", "pec_monte_carlo.py", "manuscript_data.py"):
        options = ["--retime"] if args.retime and script == "heavy_hex.py" else []
        subprocess.run([sys.executable, script, *options], cwd=root, env=env, check=True)
    if not args.data_only:
        if shutil.which("tectonic"):
            compiler = ["tectonic", "-X", "compile", "graph_pec_v4.tex"]
        elif shutil.which("latexmk"):
            compiler = ["latexmk", "-pdf", "graph_pec_v4.tex"]
        else:
            parser.error("Install Tectonic or latexmk, or run with --data-only.")
        subprocess.run(compiler, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
