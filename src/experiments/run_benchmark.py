"""
Full benchmark on synthetic SPM / SICM / STEM data with known ground truth.
Swap `load_data` for the challenge datasets (fillgaps.io.load_image / load_stack).

  python experiments/run_benchmark.py --out results          (~15 min on 2 CPU cores)
  python experiments/run_benchmark.py --out results --quick  (~3 min)
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fillgaps.synthetic import make_image, make_series, SPMScene, to01
from fillgaps.masks import make_mask
from fillgaps.reconstruct import reconstruct
from fillgaps.metrics import evaluate, reliability_curve, radial_psd
from fillgaps.acquisition import simulate_sequence, adaptive_line_scan

PATTERNS = ["random_lines", "regular_lines", "pixel_runs", "random_pixels", "blocks"]
CMAP = dict(spm="afmhot", sicm="afmhot", stem="gray")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------
def exp_patterns(out, quick):
    """Effect of skipping pattern and amount; GP vs line-interpolation baseline."""
    rows, rel = [], {}
    fracs = [0.5] if quick else [0.25, 0.5, 0.75]
    data = {"spm": make_image("spm", seed=101), "stem": make_image("stem", seed=102)}
    for mod, gt in data.items():
        for pat in PATTERNS:
            for f in fracs:
                if pat == "blocks" and f > 0.5:
                    continue
                m = make_mask(gt.shape, pat, f, seed=7)
                t0 = time.time()
                o = reconstruct(gt, m, modality="auto", n_samples=16)
                dt = time.time() - t0
                r = evaluate(gt, o["mean"], m, o["std"], o["samples"], mod)
                rows.append(dict(modality=mod, pattern=pat, missing=f, method="gp_ours", time_s=dt,
                                 detected=o["info"].get("modality"), **r))
                rel.setdefault(mod, []).append((gt, o["mean"], o["std"], ~m))
                lin = reconstruct(gt, m, method="linear")["mean"]
                rows.append(dict(modality=mod, pattern=pat, missing=f, method="linear_interp",
                                 **evaluate(gt, lin, m, modality=mod)))
                log(f"patterns {mod} {pat} {f}: psnr {r['psnr_missing']:.2f} cov90 {r['coverage_90']:.2f} ({dt:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "patterns.csv", index=False)

    # figure: PSNR / SSIM vs missing fraction per pattern
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for i, mod in enumerate(["spm", "stem"]):
        for j, met in enumerate(["psnr_missing", "ssim_missing"]):
            a = ax[i, j]
            for k, pat in enumerate(PATTERNS):
                for meth, ls in (("gp_ours", "-"), ("linear_interp", ":")):
                    d = df[(df.modality == mod) & (df.pattern == pat) & (df.method == meth)]
                    a.plot(d.missing, d[met], ls, marker="o", color=f"C{k}",
                           label=f"{pat}" if meth == "gp_ours" else None)
            a.set_title(f"{mod.upper()} - {met}  (solid: ours, dotted: linear)")
            a.set_xlabel("missing fraction")
            a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_patterns.png", dpi=110)
    plt.close(fig)

    # reliability diagram
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, mod in zip(ax, ["spm", "stem"]):
        for (gt, mean, std, miss) in rel[mod]:
            g, c = reliability_curve(gt, mean, std, miss)
            a.plot(g, c, color="C0", alpha=.35)
        a.plot([0, 1], [0, 1], "k--")
        a.set_title(f"{mod.upper()} calibration (all patterns)")
        a.set_xlabel("nominal coverage")
        a.set_ylabel("empirical coverage on missing px")
    fig.tight_layout()
    fig.savefig(out / "fig_calibration.png", dpi=110)
    plt.close(fig)
    return df


# --------------------------------------------------------------------------
def exp_gallery(out):
    for mod, gt, pat, f in [("spm", make_image("spm", seed=103), "random_lines", 0.6),
                            ("stem", make_image("stem", seed=104), "random_lines", 0.6),
                            ("stem", make_image("stem", seed=105), "blocks", 0.25)]:
        m = make_mask(gt.shape, pat, f, seed=3)
        o = reconstruct(gt, m, modality="auto", n_samples=16)
        lin = reconstruct(gt, m, method="linear")["mean"]
        panels = [("ground truth", gt), ("measured (black = skipped)", np.where(m, gt, 0)),
                  ("linear interp", lin), ("posterior mean (ours)", o["mean"]),
                  ("posterior sample", o["samples"][0]), ("posterior std", o["std"]),
                  ("confidence P(|err|<0.05)", o["confidence"]), ("|error| (ours)", np.abs(o["mean"] - gt))]
        fig, ax = plt.subplots(2, 4, figsize=(16, 8.4))
        for a, (t, im) in zip(ax.ravel(), panels):
            cm = CMAP[mod] if t in ("ground truth", "linear interp", "posterior mean (ours)",
                                    "posterior sample", "measured (black = skipped)") else "viridis"
            h = a.imshow(im, cmap=cm, vmin=0 if cm != "viridis" else None, vmax=1 if cm != "viridis" else None)
            a.set_title(t)
            a.axis("off")
            if cm == "viridis":
                plt.colorbar(h, ax=a, fraction=.046)
        r = evaluate(gt, o["mean"], m, o["std"], o["samples"], mod)
        fig.suptitle(f"{mod.upper()} {pat} {int(f*100)}% missing | PSNR(miss) {r['psnr_missing']:.1f} dB, "
                     f"SSIM {r['ssim_missing']:.3f}, cov90 {r['coverage_90']:.2f}")
        fig.tight_layout()
        fig.savefig(out / f"fig_gallery_{mod}_{pat}.png", dpi=90)
        plt.close(fig)
        log(f"gallery {mod} {pat}")


# --------------------------------------------------------------------------
def exp_generalisation(out):
    """Unseen conditions: different lattice type/constant, SICM smoothing, rough substrate."""
    cases = [
        ("stem", "square lattice a=14", dict(lattice="square", a=14.0)),
        ("stem", "hex lattice a=8", dict(a=8.0)),
        ("stem", "hex a=11, high noise", dict()),
        ("sicm", "SICM cells", dict()),
        ("spm", "cells on smooth glass", dict(bg_rough=0.04)),
        ("spm", "very rough substrate", dict(bg_rough=0.6)),
    ]
    rows = []
    for i, (mod, name, kw) in enumerate(cases):
        if mod == "stem":
            from fillgaps.synthetic import STEMScene
            sc = STEMScene((256, 256), rng=200 + i, **kw)
            gt = to01(sc.render(0, noise=0.08 if "noise" in name else 0.03))
        else:
            gt = make_image(mod, seed=200 + i, **kw)
        for pat in ["random_lines", "regular_lines"]:
            m = make_mask(gt.shape, pat, 0.5, seed=1)
            o = reconstruct(gt, m, modality="auto", n_samples=16)
            ev_mod = "stem" if mod == "stem" else "spm"
            r = evaluate(gt, o["mean"], m, o["std"], o["samples"], ev_mod)
            lin = evaluate(gt, reconstruct(gt, m, method="linear")["mean"], m, modality=ev_mod)
            rows.append(dict(case=name, pattern=pat, detected=o["info"].get("modality"),
                             psnr_ours=r["psnr_missing"], psnr_linear=lin["psnr_missing"],
                             ssim_ours=r["ssim_missing"], ssim_linear=lin["ssim_missing"],
                             coverage_90=r["coverage_90"], z_std=r["z_std"],
                             psd_logdist_mean=r["psd_logdist"], psd_logdist_sample=r["psd_logdist_sample"],
                             lattice_err_ours=r.get("lattice_err"), lattice_err_linear=lin.get("lattice_err")))
            log(f"general {name} {pat}: {r['psnr_missing']:.2f} vs {lin['psnr_missing']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "generalisation.csv", index=False)
    return df


# --------------------------------------------------------------------------
def exp_sequence(out, quick):
    rows = []
    T = 5 if quick else 7
    seqs = {"spm": make_series("spm", T, seed=301, speed=2.5),
            "stem": make_series("stem", T, seed=302)}
    budgets = [0.6] if quick else [0.5, 0.67]
    for mod, fr in seqs.items():
        for b in budgets:
            for strat in ["predictive", "regular", "random", "oracle"]:
                rr, model = simulate_sequence(fr, strat, budget=b, modality=mod, n_samples=8)
                for r in rr[1:]:
                    rows.append(dict(modality=mod, budget=b, **r))
                log(f"sequence {mod} b={b} {strat}: psnr {np.mean([r['psnr_missing'] for r in rr[1:]]):.2f}")
            rr, _ = simulate_sequence(fr, "regular", budget=b, modality=mod, n_samples=8, temporal_prior=False)
            for r in rr[1:]:
                rows.append(dict(modality=mod, budget=b, **{**r, "strategy": "regular_no_temporal_prior"}))
    df = pd.DataFrame(rows)
    df.to_csv(out / "sequence.csv", index=False)
    summ = df.groupby(["modality", "budget", "strategy"])[
        ["psnr_global", "ssim_global", "psnr_missing", "coverage_90", "risk_err_spearman"]].mean().round(3)
    summ.to_csv(out / "sequence_summary.csv")

    # illustrate one predicted skip plan
    fr = seqs["spm"]
    rr, model = simulate_sequence(fr, "predictive", budget=0.6, modality="spm", n_samples=8)
    risk = model.line_risk()
    scan = model.plan(budget=0.6)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1, 1, .5]))
    ax[0].imshow(model.recons[-1], cmap="afmhot"); ax[0].set_title("last reconstructed frame t")
    ax[1].imshow(model.predict_frame(), cmap="afmhot")
    for r in np.flatnonzero(~scan):
        ax[1].axhline(r, color="cyan", lw=.4, alpha=.6)
    ax[1].set_title("predicted frame t+1, cyan = lines to SKIP")
    ax[2].plot(risk, np.arange(len(risk)), "k", lw=.8)
    ax[2].invert_yaxis(); ax[2].set_title("predicted line risk"); ax[2].set_xlabel("pred. RMSE if skipped")
    for a in ax[:2]:
        a.axis("off")
    fig.tight_layout(); fig.savefig(out / "fig_next_frame_plan.png", dpi=100); plt.close(fig)
    return summ


# --------------------------------------------------------------------------
def exp_fewest_lines(out, quick):
    rows = []
    cases = {"spm_heterogeneous": make_image("spm", seed=7, bg_rough=0.04, n_cells=4),
             "stem": make_image("stem", seed=401)}
    for name, gt in cases.items():
        mod = "stem" if "stem" in name else "spm"
        res = adaptive_line_scan(gt, mod, start_frac=0.12 if mod == "stem" else 0.15,
                                 batch_lines=12, max_frac=0.4 if mod == "stem" else 0.6)
        for h in res["history"]:
            rows.append(dict(case=name, strategy="adaptive_uncertainty", **h))
        for f in np.arange(0.15, 0.61, 0.075) if mod == "spm" else np.arange(0.12, 0.41, 0.05):
            m = make_mask(gt.shape, "regular_lines", 1 - f, seed=0)
            o = reconstruct(gt, m, modality=mod, n_samples=8)
            r = evaluate(gt, o["mean"], m, o["std"], None, mod)
            rows.append(dict(case=name, strategy="regular", scanned_frac=float(m[:, 0].mean()),
                             true_rmse=float(np.sqrt(np.mean((o["mean"] - gt) ** 2))),
                             predicted_rmse=float(np.sqrt(np.mean(o["std"] ** 2))), **r))
        log(f"fewest-lines {name} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "fewest_lines.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, name in zip(ax, cases):
        for strat, c in (("adaptive_uncertainty", "C3"), ("regular", "C0")):
            d = df[(df.case == name) & (df.strategy == strat)]
            a.plot(d.scanned_frac, d.true_rmse, "o-", color=c, label=f"{strat} (true RMSE)")
            if strat.startswith("adaptive"):
                a.plot(d.scanned_frac, d.predicted_rmse, "x--", color=c, label="adaptive (predicted RMSE, no GT)")
        a.set_title(name); a.set_xlabel("fraction of lines scanned"); a.set_ylabel("RMSE (whole image)")
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_fewest_lines.png", dpi=110); plt.close(fig)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = a.only or ["patterns", "gallery", "generalisation", "sequence", "fewest"]
    if "patterns" in todo: exp_patterns(out, a.quick)
    if "gallery" in todo: exp_gallery(out)
    if "generalisation" in todo: exp_generalisation(out)
    if "sequence" in todo: exp_sequence(out, a.quick)
    if "fewest" in todo: exp_fewest_lines(out, a.quick)
    log("done")


if __name__ == "__main__":
    main()
