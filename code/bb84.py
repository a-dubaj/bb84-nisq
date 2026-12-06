"""
BB84 on NISQ hardware vs. noisy simulation.

Each qubit in a circuit is one independent BB84 round:
  Alice : prepares a bit in Z (basis 0) or X (basis 1)
  Channel: optional idle delay tau (decoherence as a proxy for channel noise)
  Eve   : (with probability --eve-frac per round) intercept-resend:
          basis change, mid-circuit measurement, basis change back
  Bob   : measures in a random basis

Every round is saved to raw CSV (one row per round), together with the
physical qubit it ran on. Device calibration (T1, T2, readout error) is saved
to a separate CSV. All figures are produced by analyze.py from these files.

Examples:
  python code/bb84.py --mode ideal --eve-frac 0 1
  python code/bb84.py --mode fake  --delay-us 0 25 50 100 150 200 --eve-frac 0 1
  python code/bb84.py --mode fake  --eve-frac 0 0.1 0.2 0.3 0.5 0.75 1
  python code/bb84.py --mode ibm   --qubits 100 --circuits 10 --shots 20 --delay-us 0 50 100 200 --eve-frac 0 1
  python code/bb84.py --mode ibm   --backend ibm_fez --dd xx --delay-us 0 50 100 200
  python code/bb84.py --mode ibm   --backend ibm_fez --layout sparse --delay-us 0 50 100 200
"""
import argparse
import csv
import os
from datetime import datetime, timezone

import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister, transpile
from qiskit.circuit.library import XGate
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling
from qiskit_aer import AerSimulator

# Dynamical-decoupling sequences inserted into every idle period. Both are identity overall
# and use only X, which is native on IBM Heron devices (Y is not):
#   xx : X - X          double echo; refocuses static frequency shifts like a Hahn echo
#   x4 : X - X - X - X  CPMG-4; shorter spacing, suppresses faster noise as well
DD_SEQUENCES = {"xx": [XGate(), XGate()], "x4": [XGate()] * 4}


def bb84_circuit(alice_bits, alice_bases, bob_bases, eve_mask, eve_bases, delay_us=0.0):
    n = len(alice_bits)
    q = QuantumRegister(n, "q")
    bob = ClassicalRegister(n, "bob")
    regs = [q, bob]
    with_eve = eve_mask.any()
    if with_eve:
        eve = ClassicalRegister(n, "eve")
        regs.append(eve)
    qc = QuantumCircuit(*regs)

    for i in range(n):                       # Alice
        if alice_bits[i]:
            qc.x(i)
        if alice_bases[i]:
            qc.h(i)
    qc.barrier()

    if delay_us > 0:                         # channel
        for i in range(n):
            qc.delay(delay_us, i, unit="us")
        qc.barrier()

    if with_eve:                             # Eve (intercept-resend)
        for i in range(n):
            if not eve_mask[i]:
                continue
            if eve_bases[i]:
                qc.h(i)
            qc.measure(i, eve[i])
            if eve_bases[i]:
                qc.h(i)
        qc.barrier()

    for i in range(n):                       # Bob
        if bob_bases[i]:
            qc.h(i)
        qc.measure(i, bob[i])
    return qc


def get_backend(mode, name=None):
    if mode == "ideal":
        return AerSimulator(), "aer_ideal"
    if mode == "fake":
        import qiskit_ibm_runtime.fake_provider as fp
        # --backend picks a fake device, e.g. fake_fez -> FakeFez (default: FakeSherbrooke)
        cls = "".join(w.capitalize() for w in (name or "fake_sherbrooke").split("_"))
        fake = getattr(fp, cls)()
        return AerSimulator.from_backend(fake), fake.name
    if mode == "ibm":
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
        b = service.backend(name) if name else service.least_busy(operational=True, simulator=False)
        return b, b.name
    raise ValueError(mode)


def save_calibration(backend, device, outdir, stamp):
    """T1, T2 [us] and readout error per physical qubit, as reported at run time.
    One file per run (calibration_<device>_<UTC time>.csv), so later runs never
    overwrite the calibration that belongs to earlier data."""
    path = os.path.join(outdir, f"calibration_{device}_{stamp.replace(':', '-')[:19]}.csv")
    target = getattr(backend, "target", None)
    if target is None or target.qubit_properties is None:
        return
    rows = []
    for i, qp in enumerate(target.qubit_properties):
        if qp is None:
            continue
        ro = None
        if "measure" in target and (i,) in target["measure"]:
            p = target["measure"][(i,)]
            ro = p.error if p is not None else None
        rows.append(dict(device=device, qubit=i, cal_time=stamp,
                         t1_us=(qp.t1 or np.nan) * 1e6,
                         t2_us=(qp.t2 or np.nan) * 1e6,
                         readout_error=ro))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"calibration -> {path} ({len(rows)} qubits)")


def sparse_layout(backend, n, max_readout_error=0.05):
    """Pick n physical qubits such that no two are directly coupled, so that no active
    qubit has an active neighbour (neighbours stay idle in |0>). Qubits with a missing
    T2 or a large readout error are skipped."""
    target = backend.target
    cmap = target.build_coupling_map()
    neigh = {q: set() for q in range(target.num_qubits)}
    for a, b in cmap.get_edges():
        neigh[a].add(b); neigh[b].add(a)
    chosen = []
    for q in range(target.num_qubits):
        qp = target.qubit_properties[q] if target.qubit_properties else None
        if qp is None or qp.t2 is None:
            continue
        m = target["measure"].get((q,)) if "measure" in target else None
        if m is not None and m.error is not None and m.error > max_readout_error:
            continue
        if neigh[q] & set(chosen):
            continue
        chosen.append(q)
        if len(chosen) == n:
            return chosen
    raise ValueError(f"only {len(chosen)} non-adjacent good qubits available, asked for {n}")


def run_config(backend, mode, n_qubits, n_circuits, eve_frac, delay_us, rng, shots=1, dd="none",
               layout=None):
    """Each shot of a circuit is an independent physical execution of the same
    prepared rounds, so it yields n_qubits new BB84 rounds. More shots per circuit
    = far more rounds for almost the same QPU overhead."""
    circuits, meta = [], []
    for _ in range(n_circuits):
        ab = rng.integers(0, 2, n_qubits)
        aB = rng.integers(0, 2, n_qubits)
        bB = rng.integers(0, 2, n_qubits)
        eM = rng.random(n_qubits) < eve_frac
        eB = rng.integers(0, 2, n_qubits)
        circuits.append(bb84_circuit(ab, aB, bB, eM, eB, delay_us))
        meta.append((ab, aB, bB, eM))

    if dd != "none" and mode != "ideal":
        # transpile, then fill idle periods (incl. the channel delay) with a DD sequence
        isa = transpile(circuits, backend, optimization_level=1, seed_transpiler=1,
                        initial_layout=layout)
        layouts = [tc.layout.final_index_layout() for tc in isa]   # the DD pass drops .layout
        pm = PassManager([ALAPScheduleAnalysis(target=backend.target),
                          PadDynamicalDecoupling(target=backend.target, dd_sequence=DD_SEQUENCES[dd])])
        isa = pm.run(isa)
    else:
        sched = "alap" if (delay_us > 0 and mode != "ideal") else None
        isa = transpile(circuits, backend, optimization_level=1, seed_transpiler=1,
                        scheduling_method=sched, initial_layout=layout)
        layouts = [tc.layout.final_index_layout() if tc.layout is not None else list(range(n_qubits))
                   for tc in isa]

    if mode == "ibm":
        from qiskit_ibm_runtime import SamplerV2 as Sampler
        job = Sampler(mode=backend).run(isa, shots=shots)
        print(f"      job {job.job_id()} submitted, waiting in queue...", flush=True)
        result = job.result()
        per_circuit = [r.data.bob.get_bitstrings() for r in result]          # list of `shots` strings
    else:
        result = backend.run(isa, shots=shots, memory=True).result()
        # registers are space-separated, first register ("bob") is right-most
        per_circuit = [[m.split(" ")[-1] for m in result.get_memory(i)] for i in range(len(isa))]

    rows = []
    for c, ((ab, aB, bB, eM), shots_bs, tc) in enumerate(zip(meta, per_circuit, isa)):
        layout = layouts[c]
        for sh, bs in enumerate(shots_bs):
            bits = [int(ch) for ch in bs[::-1]]           # little-endian -> logical order
            for i in range(n_qubits):
                rows.append(dict(circuit=c, logical_qubit=i, physical_qubit=layout[i],
                                 alice_bit=int(ab[i]), alice_basis=int(aB[i]),
                                 bob_basis=int(bB[i]), bob_bit=bits[i], eve=int(eM[i]), shot=sh))
    return rows


COLUMNS = ["circuit", "logical_qubit", "physical_qubit", "alice_bit", "alice_basis", "bob_basis",
           "bob_bit", "eve", "shot", "mode", "device", "eve_frac", "delay_us", "timestamp", "dd", "seed",
           "layout"]
DEFAULTS = {"shot": 0, "dd": "none", "seed": 42, "layout": "auto"}   # values implied for runs made by older versions


def migrate_csv(path):
    """Bring an existing rounds.csv to the current column set (adds missing columns with
    their implied defaults). Keeps a backup copy the first time it changes the file."""
    import pandas as pd
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if not missing:
        return
    backup = path + ".bak"
    if not os.path.exists(backup):
        df.to_csv(backup, index=False)
    for c in missing:
        df[c] = DEFAULTS.get(c, "")
    df[COLUMNS].to_csv(path, index=False)
    print(f"migrated {path}: added columns {missing} (backup: {backup})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ideal", "fake", "ibm"], default="fake")
    ap.add_argument("--qubits", type=int, default=20)
    ap.add_argument("--circuits", type=int, default=100)
    ap.add_argument("--shots", type=int, default=1,
                    help="executions per circuit; each shot gives --qubits new rounds")
    ap.add_argument("--backend", default=None,
                    help="IBM device (e.g. ibm_fez; default: least busy) or fake device "
                         "for --mode fake (e.g. fake_fez; default: fake_sherbrooke)")
    ap.add_argument("--dd", choices=["none", "xx", "x4"], default="none",
                    help="dynamical decoupling in idle periods (default: none)")
    ap.add_argument("--layout", choices=["auto", "sparse"], default="auto",
                    help="auto: transpiler's choice (neighbouring qubits); "
                         "sparse: no two active qubits adjacent")
    ap.add_argument("--eve-frac", type=float, nargs="+", default=[0.0],
                    help="fraction of rounds intercepted by Eve")
    ap.add_argument("--delay-us", type=float, nargs="+", default=[0.0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    backend, device = get_backend(args.mode, args.backend)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if args.mode != "ideal":
        save_calibration(backend, device, args.outdir, stamp)
    layout = sparse_layout(backend, args.qubits) if args.layout == "sparse" else None
    if layout:
        print(f"sparse layout (no two qubits adjacent): {layout}")

    raw_path = os.path.join(args.outdir, "rounds.csv")
    new_file = not os.path.exists(raw_path)
    if not new_file:
        migrate_csv(raw_path)
    with open(raw_path, "a", newline="") as f:
        w = None
        for ef in args.eve_frac:
            for d_us in args.delay_us:
                rows = run_config(backend, args.mode, args.qubits, args.circuits, ef, d_us, rng,
                                  args.shots, args.dd, layout if args.mode != "ideal" else None)
                for r in rows:
                    r.update(mode=args.mode, device=device, eve_frac=ef, delay_us=d_us, timestamp=stamp,
                             dd=args.dd, seed=args.seed, layout=args.layout)
                if w is None:
                    w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="raise")
                    if new_file:
                        w.writeheader()
                w.writerows(rows)
                sift = [r for r in rows if r["alice_basis"] == r["bob_basis"]]
                q = np.mean([r["alice_bit"] != r["bob_bit"] for r in sift])
                print(f"{args.mode:5s} {args.layout:6s} dd={args.dd:4s} eve_frac={ef:<4} delay={d_us:>6}us  "
                      f"QBER={q:.4f}  sifted={len(sift)}")


if __name__ == "__main__":
    main()
