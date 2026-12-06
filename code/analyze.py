"""
Analysis and figures for the BB84-on-NISQ paper.

Input : data/rounds.csv, data/calibration_<device>.csv   (from bb84.py)
Output: paper/figures/*.pdf (for LaTeX) + *.png (preview), paper/figures/summary.csv
Run from the repository root:  python code/analyze.py

Figures
  fig1_summary        QBER at tau=0 for every backend, with/without Eve
  fig2_qber_vs_delay  QBER vs idle delay, measured + T1/T2 model
  fig3_basis_split    QBER in Z vs X basis vs delay (T1 vs T2 signature)
  fig4_eve_fraction   QBER vs fraction of intercepted rounds (detectability)
  fig5_per_qubit      per-physical-qubit QBER vs T1 and T2
  fig6_key_rate       asymptotic secret-key fraction r = 1 - 2 h(QBER)
  fig7_pred_vs_meas   QBER predicted from calibration vs measured (per qubit / delay / basis)

Style: standard physics-journal figures (Computer Modern fonts, inward ticks,
single-column width). Backends differ by colour AND marker; Eve = open markers.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_ap = argparse.ArgumentParser()
_ap.add_argument("--data", default="data")
_ap.add_argument("--figures", default="paper/figures")
_args, _ = _ap.parse_known_args()
DATA = _args.data
FIG = _args.figures
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- style
# Classic physics-journal look: Computer Modern fonts (match LaTeX), ticks on all
# sides pointing inwards, no grid, single-column width (3.4 in).
COL = 3.4                      # single-column width [in]
COLORS = {"ideal": "0.45", "fake": "#1f77b4", "ibm": "#d62728"}
LABELS = {"ideal": "Ideal simulation", "fake": "Noisy simulation", "ibm": "IBM hardware"}
MARKERS = {"ideal": "^", "fake": "o", "ibm": "s"}
BASIS = {0: ("#1f77b4", "o", "Z basis"), 1: ("#ff7f0e", "s", "X basis")}
THRESH = 0.11

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "xtick.minor.size": 2, "ytick.minor.size": 2,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.handlelength": 1.8,
    "lines.linewidth": 1.0, "lines.markersize": 4,
    "errorbar.capsize": 2,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# ---------------------------------------------------------------- helpers
def load():
    df = pd.read_csv(os.path.join(DATA, "rounds.csv"))
    df = df[df.alice_basis == df.bob_basis].copy()          # sifting
    df["err"] = (df.alice_bit != df.bob_bit).astype(int)
    cal = [pd.read_csv(p) for p in glob.glob(os.path.join(DATA, "calibration_*.csv"))]
    cal = pd.concat(cal) if cal else pd.DataFrame(
        columns=["device", "qubit", "t1_us", "t2_us", "readout_error"])
    return df, cal


def qber_table(df, by):
    g = df.groupby(by)["err"].agg(["mean", "count"]).reset_index()
    g = g.rename(columns={"mean": "qber", "count": "n"})
    g["se"] = np.sqrt(g.qber * (1 - g.qber) / g.n)
    return g


def agg_delay(g):
    t = g.groupby("delay_us").agg(qber=("err", "mean"), n=("err", "size"),
                                  model=("model", "mean")).reset_index()
    t["se"] = np.sqrt(t.qber * (1 - t.qber) / t.n)
    return t


def h2(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def add_model(df, cal):
    """Expected error per sifted round from the simple decoherence model:
       Z basis: p = bit * (1 - exp(-tau/T1));  X basis: p = (1 - exp(-tau/T2)) / 2
       e = ro + (1 - 2 ro) p;  intercepted round: e + (1 - 2e)/4."""
    m = df.merge(cal, left_on=["device", "physical_qubit"], right_on=["device", "qubit"], how="left")
    for c in ("t1_us", "t2_us", "readout_error"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    tau = m.delay_us.to_numpy(dtype=float)
    ro = m.readout_error.fillna(0).to_numpy(dtype=float)
    t1 = m.t1_us.fillna(np.inf).to_numpy(dtype=float)
    t2 = m.t2_us.fillna(np.inf).to_numpy(dtype=float)
    pz = (m.alice_bit.values == 1) * (1 - np.exp(-tau / t1))
    px = 0.5 * (1 - np.exp(-tau / t2))
    p_dec = np.where(m.alice_basis.values == 0, pz, px)
    e = ro + (1 - 2 * ro) * p_dec
    e = np.where(m.eve.values == 1, e + (1 - 2 * e) * 0.25, e)
    m["model"] = e
    return m


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    print("saved", name)


def threshold(ax, label=True):
    ax.axhline(THRESH, color="0.3", lw=0.7, ls="--", zorder=0,
               label="11% bound" if label else None)


def pct(ax, axis="y"):
    f = plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


# ---------------------------------------------------------------- figures
def fig1_summary(df):
    d = df[(df.delay_us == 0) & (df.eve_frac.isin([0, 1]))]
    t = qber_table(d, ["mode", "eve_frac"])
    modes = [m for m in ["ideal", "fake", "ibm"] if m in t["mode"].values]
    x = np.arange(len(modes)); w = 0.35
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for k, ef in enumerate([0, 1]):
        sub = t[t.eve_frac == ef].set_index("mode").reindex(modes)
        ax.bar(x + (k - 0.5) * w, sub.qber, w, yerr=sub.se,
               color="0.35" if ef == 0 else "white", edgecolor="0.15", lw=0.6,
               hatch=None if ef == 0 else "///", error_kw=dict(lw=0.7, capsize=2),
               label="No eavesdropper" if ef == 0 else "Intercept-resend")
    threshold(ax)
    ax.axhline(0.25, color="0.3", lw=0.7, ls=":", zorder=0, label="25% (ideal attack)")
    ax.set_xticks(x, [LABELS[m] for m in modes])
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_ylabel(r"QBER (%)")
    pct(ax)
    ax.set_ylim(0, max(0.42, t.qber.max() + 0.14))
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0)
    save(fig, "fig1_summary")
    t.to_csv(os.path.join(FIG, "summary.csv"), index=False)


def fig2_qber_vs_delay(m):
    d = m[(m["mode"] != "ideal") & (m.eve_frac.isin([0, 1]))]
    if d.delay_us.nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    for (mode, ef), g in d.groupby(["mode", "eve_frac"]):
        t = agg_delay(g)
        c = COLORS[mode]
        ax.plot(t.delay_us, t.model, color=c, lw=0.8, ls="-" if ef == 0 else "--", zorder=1)
        ax.errorbar(t.delay_us, t.qber, yerr=t.se, fmt=MARKERS[mode], color=c, ms=4, elinewidth=0.7,
                    mfc=c if ef == 0 else "white", mec=c, mew=0.8, zorder=2,
                    label=f"{LABELS[mode]}{', with Eve' if ef else ''}")
    threshold(ax, label=False)
    ax.set_xlabel(r"Idle delay $\tau$ ($\mu$s)")
    ax.set_ylabel(r"QBER (%)")
    pct(ax)
    ax.set_ylim(0, None)
    ax.legend(loc="lower right")
    save(fig, "fig2_qber_vs_delay")


def fig3_basis_split(m):
    d = m[(m["mode"] != "ideal") & (m.eve_frac == 0)]
    if d.delay_us.nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    multi = d["mode"].nunique() > 1
    for mode, g in d.groupby("mode"):
        for basis in (0, 1):
            c, mk, name = BASIS[basis]
            t = agg_delay(g[g.alice_basis == basis])
            primary = (not multi) or mode == "ibm"
            ax.plot(t.delay_us, t.model, color=c, lw=0.8, ls="--" if primary else ":", zorder=1)
            ax.errorbar(t.delay_us, t.qber, yerr=t.se, fmt=mk, color=c, ms=4, elinewidth=0.7,
                        mfc=c if primary else "white", mec=c, mew=0.8, zorder=2,
                        label=f"{name}{' (' + LABELS[mode] + ')' if multi else ''}")
    threshold(ax, label=False)
    ax.set_xlabel(r"Idle delay $\tau$ ($\mu$s)")
    ax.set_ylabel(r"QBER (%)")
    pct(ax)
    ax.set_ylim(0, None)
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], color="0.3", lw=0.8, ls="--")); l.append("$T_1$/$T_2$ model")
    ax.legend(h, l, loc="lower right")
    save(fig, "fig3_basis_split")


def fig4_eve_fraction(m):
    """QBER vs intercepted fraction f. Thin dotted: ideal theory e0 + (1-2e0) f/4.
    Solid: weighted linear fit to the measured points (if >= 3 values of f);
    f_max (QBER = 11%) is taken from the fit when available, otherwise from theory."""
    d = m[(m.delay_us == 0)]
    if d.eve_frac.nunique() < 3:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    f = np.linspace(0, 1, 101)
    fits = {}
    for k, (mode, g) in enumerate(d.groupby("mode")):
        c = COLORS[mode]
        t = g.groupby("eve_frac").agg(qber=("err", "mean"), n=("err", "size")).reset_index()
        t["se"] = np.sqrt(t.qber * (1 - t.qber) / t.n)
        e0 = t.loc[t.eve_frac == 0, "qber"].iloc[0] if (t.eve_frac == 0).any() else 0
        ax.plot(f, e0 + (1 - 2 * e0) * f / 4, color=c, lw=0.7, ls=":", zorder=1)
        if len(t) >= 3:
            w = t.n / np.maximum(t.qber * (1 - t.qber), 1e-3)
            A = np.vstack([np.ones(len(t)), t.eve_frac]).T
            cov = np.linalg.inv(A.T @ (A * w.values[:, None]))
            b0, b1 = cov @ (A.T @ (w.values * t.qber.values))
            fits[mode] = (b0, b1, np.sqrt(cov[1, 1]))
            ax.plot(f, b0 + b1 * f, color=c, lw=0.9, zorder=1)
            fmax = (THRESH - b0) / b1
        else:
            fmax = (THRESH - e0) / ((1 - 2 * e0) / 4)
        ax.errorbar(t.eve_frac, t.qber, yerr=t.se, fmt=MARKERS[mode], color=c, ms=4,
                    elinewidth=0.7, mec=c, zorder=2, label=LABELS[mode])
        if 0 < fmax < 1:
            ax.axvline(fmax, color=c, lw=0.6, ls="--", zorder=0)
            ax.text(fmax + 0.012, 0.012 + 0.10 * k, f"$f_{{\\max}}={fmax:.2f}$",
                    fontsize=7, color=c, rotation=90, va="bottom", ha="left")
    threshold(ax, label=False)
    ax.set_xlabel(r"Intercepted fraction $f$")
    ax.set_ylabel(r"QBER (%)")
    pct(ax)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 0.32)
    ax.legend(loc="lower right")
    save(fig, "fig4_eve_fraction")
    for mode, (b0, b1, sb1) in fits.items():
        print(f"  fig4 fit [{mode}]: QBER = {b0:.4f} + {b1:.4f}(+-{sb1:.4f}) f ; "
              f"theory slope {(1 - 2 * b0) / 4:.4f} ; f_max = {(THRESH - b0) / b1:.3f}")


def fig5_per_qubit(m):
    d = m[(m["mode"] != "ideal") & (m.eve_frac == 0) & m.t1_us.notna()]
    if d.empty:
        return
    tau = d.delay_us.max()
    d = d[d.delay_us == tau]
    fig, axes = plt.subplots(1, 2, figsize=(2 * COL, 2.4), sharey=True)
    for ax, basis, col, lab, tag in [(axes[0], 0, "t1_us", r"$T_1$ ($\mu$s)", "(a)"),
                                     (axes[1], 1, "t2_us", r"$T_2$ ($\mu$s)", "(b)")]:
        for mode, g in d[d.alice_basis == basis].groupby("mode"):
            c = COLORS[mode]
            t = g.groupby("physical_qubit").agg(qber=("err", "mean"), n=("err", "size"),
                                                x=(col, "first"), ro=("readout_error", "first")).reset_index()
            t["se"] = np.sqrt(t.qber * (1 - t.qber) / t.n)
            xs = np.linspace(t.x.min() * 0.9, t.x.max() * 1.05, 200)
            ro = t.ro.mean()
            ax.plot(xs, ro + (1 - 2 * ro) * 0.5 * (1 - np.exp(-tau / xs)), color=c, lw=0.8, zorder=1)
            ax.errorbar(t.x, t.qber, yerr=t.se, fmt=MARKERS[mode], color=c, ms=3.5, elinewidth=0.5,
                        alpha=0.85, zorder=2, label=LABELS[mode])
            r = np.corrcoef(t.x, t.qber)[0, 1] if len(t) > 2 else np.nan
            ax.text(0.96, 0.93, f"$r = {r:.2f}$", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.set_title(tag, loc="left", fontsize=9, pad=3)
        ax.set_xlabel(lab)
    axes[0].set_ylabel(r"QBER (%)")
    pct(axes[0])
    axes[1].legend(loc="lower left")
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig5_per_qubit")


def fig5_per_qubit_col(m):
    """Single-column version of fig5 (two stacked panels) for the 2-page digest."""
    d = m[(m["mode"] != "ideal") & (m.eve_frac == 0) & m.t1_us.notna()]
    if d.empty:
        return
    tau = d.delay_us.max()
    d = d[d.delay_us == tau]
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.6))
    for ax, basis, col, lab, tag in [(axes[0], 0, "t1_us", r"$T_1$ ($\mu$s)", "(a) Z basis"),
                                     (axes[1], 1, "t2_us", r"$T_2$ ($\mu$s)", "(b) X basis")]:
        for mode, g in d[d.alice_basis == basis].groupby("mode"):
            c = COLORS[mode]
            t = g.groupby("physical_qubit").agg(qber=("err", "mean"), n=("err", "size"),
                                                x=(col, "first"), ro=("readout_error", "first")).reset_index()
            t["se"] = np.sqrt(t.qber * (1 - t.qber) / t.n)
            xs = np.linspace(t.x.min() * 0.9, t.x.max() * 1.05, 200)
            ro = t.ro.mean()
            ax.plot(xs, ro + (1 - 2 * ro) * 0.5 * (1 - np.exp(-tau / xs)), color=c, lw=0.8, zorder=1)
            ax.errorbar(t.x, t.qber, yerr=t.se, fmt=MARKERS[mode], color=c, ms=3.5, elinewidth=0.5,
                        alpha=0.85, zorder=2, label=LABELS[mode])
            r = np.corrcoef(t.x, t.qber)[0, 1] if len(t) > 2 else np.nan
            ax.set_title(f"$r = {r:.2f}$", loc="right", fontsize=8, pad=2)
        ax.set_title(tag, loc="left", fontsize=8, pad=2)
        ax.set_xlabel(lab, labelpad=1)
        ax.set_ylabel(r"QBER (%)")
        pct(ax)
    fig.subplots_adjust(hspace=0.55)
    save(fig, "fig5_per_qubit_col")


def fig7_pred_vs_meas(m):
    """Calibration-model prediction vs measured QBER, per physical qubit, delay and basis.
    Light markers: individual (qubit, tau) cells; dark markers: binned means."""
    d = m[(m["mode"] != "ideal") & (m.eve_frac == 0) & (m.delay_us > 0) & m.t1_us.notna()]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(COL, 3.0))
    ax.plot([0, 0.6], [0, 0.6], color="0.3", lw=0.7, ls="--", zorder=0, label="perfect prediction")
    bins = np.linspace(0, 0.6, 7)
    for basis in (0, 1):
        c, mk, name = BASIS[basis]
        g = d[d.alice_basis == basis].groupby(["physical_qubit", "delay_us"]).agg(
            meas=("err", "mean"), pred=("model", "mean"), n=("err", "size")).reset_index()
        ax.plot(g.pred, g.meas, mk, color=c, ms=3, alpha=0.25, mew=0, zorder=1)
        g["bin"] = pd.cut(g.pred, bins)
        b = g.groupby("bin", observed=True).apply(
            lambda x: pd.Series({"pred": np.average(x.pred, weights=x.n),
                                 "meas": np.average(x.meas, weights=x.n), "n": x.n.sum()}),
            include_groups=False).dropna()
        se = np.sqrt(b.meas * (1 - b.meas) / b.n)
        ax.errorbar(b.pred, b.meas, yerr=se, fmt=mk, color=c, ms=5, mec="black", mew=0.5,
                    elinewidth=0.8, zorder=3, label=name)
        r = np.corrcoef(g.pred, g.meas)[0, 1]
        ax.text(0.97, 0.06 + 0.08 * basis, f"{name}: $r = {r:.2f}$", transform=ax.transAxes,
                ha="right", fontsize=7.5, color=c)
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 1.0)
    ax.set_xlabel(r"QBER predicted from calibration (%)")
    ax.set_ylabel(r"Measured QBER (%)")
    pct(ax); pct(ax, "x")
    ax.legend(loc="upper left")
    save(fig, "fig7_pred_vs_meas")


def fig6_key_rate(m):
    d = m[(m["mode"] != "ideal") & (m.eve_frac == 0)]
    if d.delay_us.nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for mode, g in d.groupby("mode"):
        c = COLORS[mode]
        t = g.groupby("delay_us")["err"].mean().reset_index()
        r = np.maximum(0, 1 - 2 * h2(t.err))
        ax.plot(t.delay_us, r, marker=MARKERS[mode], color=c, ms=4, lw=0.8, label=LABELS[mode])
    ax.set_xlabel(r"Idle delay $\tau$ ($\mu$s)")
    ax.set_ylabel(r"Key fraction $1-2h(e)$")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    save(fig, "fig6_key_rate")


if __name__ == "__main__":
    df, cal = load()
    m = add_model(df, cal)
    fig1_summary(df)
    fig2_qber_vs_delay(m)
    fig3_basis_split(m)
    fig4_eve_fraction(m)
    fig5_per_qubit(m)
    fig5_per_qubit_col(m)
    fig6_key_rate(m)
    fig7_pred_vs_meas(m)
