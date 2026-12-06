"""One-off repair for runs made with --dd before the fix of 2026-12-06:
the DD pass dropped the circuit layout, so `physical_qubit` was stored as 0..n-1.
For --layout sparse runs the real qubits are known (printed at run time); this
script rewrites them. A backup rounds.csv.before-fix is kept.

    python code/fix_dd_layout.py --qubits 0 2 4 6 8 10 12 14 16 17 18 19 20 22 24 26 28 30 32 34
"""
import argparse
import shutil

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="data/rounds.csv")
ap.add_argument("--qubits", type=int, nargs="+", required=True,
                help="sparse layout printed by bb84.py, in order")
args = ap.parse_args()

df = pd.read_csv(args.file)
sel = (df["layout"] == "sparse") & (df["dd"] != "none")
wrong = sel & (df["physical_qubit"] == df["logical_qubit"])
if not wrong.any():
    print("nothing to fix")
else:
    shutil.copy(args.file, args.file + ".before-fix")
    df.loc[wrong, "physical_qubit"] = df.loc[wrong, "logical_qubit"].map(dict(enumerate(args.qubits)))
    df.to_csv(args.file, index=False)
    print(f"fixed {int(wrong.sum())} rows (backup: {args.file}.before-fix)")
