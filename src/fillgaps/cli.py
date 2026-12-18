"""
Command line interface.

  python -m fillgaps.cli mask        IMG --kind random_lines --missing 0.5 --out mask.png
  python -m fillgaps.cli reconstruct IMG --mask mask.png --modality stem --out results/
  python -m fillgaps.cli evaluate    GT PRED --mask mask.png [--std std.tif] [--modality stem]
  python -m fillgaps.cli plan-next   FRAMES_DIR_OR_STACK --masks MASKS --budget 0.5 --out next_lines.npy
  python -m fillgaps.cli simulate    STACK --budget 0.5 --strategy predictive
  python -m fillgaps.cli train-bpfa  TRAIN_DIR --out bpfa.npz
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from .io import load_image, load_stack, load_mask, save_array, IMAGE_EXT
from .masks import make_mask, KINDS, lines_to_mask
from .reconstruct import reconstruct
from .metrics import evaluate


def _jsonable(d):
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in d.items()}


def cmd_mask(a):
    img = load_image(a.image)
    m = make_mask(img.shape, a.kind, a.missing, seed=a.seed)
    save_array(a.out, m)
    print(f"mask {a.kind} measured={m.mean():.3f} -> {a.out}")


def measurement_scale(data, mask):
    if data.shape != mask.shape:
        raise ValueError(f"mask shape {mask.shape} != data shape {data.shape}")
    observed = data[mask]
    if not observed.size or not np.isfinite(observed).all():
        raise ValueError("expected finite measurements and a nonempty mask")
    low, high = float(observed.min()), float(observed.max())
    return low, high - low if high > low else 1.0


def measured_input(data, mask):
    low, span = measurement_scale(data, mask)
    result = np.zeros_like(data, dtype=np.float32)
    result[mask] = (data[mask].astype(np.float64) - low) / span
    return result


def cmd_reconstruct(a):
    img = load_image(a.image, norm=False)
    mask = load_mask(a.mask, img.shape) if a.mask else ~np.isnan(img)
    img = measured_input(img, mask)
    prior = load_image(a.prior) if a.prior else None
    out = reconstruct(img, mask, modality=a.modality, method=a.method, n_samples=a.samples,
                      prior=prior, calibrate="none" if a.no_calib else "self",
                      bpfa_state=a.bpfa_state, seed=a.seed)
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    save_array(od / "mean.tif", out["mean"])
    if out.get("std") is not None:
        for k in ("std", "lo", "hi", "confidence"):
            save_array(od / f"{k}.tif", out[k])
        np.save(od / "samples.npy", out["samples"].astype(np.float16))
    (od / "info.json").write_text(json.dumps(out["info"], indent=2, default=str))
    print(f"saved to {od}  info={out['info']}")


def cmd_evaluate(a):
    gt = load_image(a.gt, norm=False)
    pred = load_image(a.pred, norm=False)
    mask = load_mask(a.mask, gt.shape)
    low, span = measurement_scale(gt, mask)
    gt = ((gt.astype(np.float64) - low) / span).astype(np.float32)
    std = load_image(a.std, norm=False) if a.std else None
    samples = np.load(a.samples).astype(np.float32) if a.samples else None
    r = evaluate(gt, pred, mask, std, samples, a.modality)
    print(json.dumps(_jsonable(r), indent=2))


def cmd_plan_next(a):
    """Given scanned frames (+ their masks) predict which lines to skip in the next frame."""
    from .temporal import SequenceModel
    frames = load_stack(a.frames, norm=False)
    if a.masks:
        masks = load_stack(a.masks, norm=False) > 0.5
    else:
        masks = np.ones_like(frames, bool)
    frames = measured_input(frames, masks)
    model = SequenceModel(frames.shape[1:])
    for f, m in zip(frames, masks):
        if m.all():
            model.update(f, np.zeros_like(f), m)
        else:
            o = reconstruct(f, m, modality=a.modality, n_samples=a.samples, prior=model.predict_frame())
            model.update(o["mean"], o["std"], m)
    scan = model.plan(budget=a.budget, tol=a.tol, max_run=a.max_run)
    np.save(a.out, scan)
    risk = model.line_risk()
    print(f"next frame: scan {scan.sum()}/{len(scan)} lines ({scan.mean():.2%}); "
          f"predicted RMSE of skipped lines <= {risk[~scan].max() if (~scan).any() else 0:.4f}")
    if a.mask_out:
        save_array(a.mask_out, lines_to_mask(frames.shape[1:], scan))


def cmd_simulate(a):
    from .acquisition import simulate_sequence
    frames = load_stack(a.stack, norm=False)
    # simulate_sequence acquires the first frame in full.
    low, span = measurement_scale(frames[0], np.ones_like(frames[0], bool))
    frames = ((frames.astype(np.float64) - low) / span).astype(np.float32)
    rows, _ = simulate_sequence(frames, a.strategy, a.budget, a.modality, n_samples=a.samples)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
               if k in ("t", "scanned_frac", "psnr_missing", "ssim_missing", "coverage_90", "risk_err_spearman")})


def cmd_train_bpfa(a):
    from .bpfa_api import train_bpfa
    files = sorted(f for f in Path(a.train_dir).iterdir() if f.suffix.lower() in IMAGE_EXT)
    imgs = [load_image(f) for f in files]
    st = train_bpfa(imgs, patch_size=a.patch, k_max=a.k, iterations=a.iters)
    st.save(a.out)
    print(f"saved {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fillgaps")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("mask")
    p.add_argument("image"); p.add_argument("--kind", choices=KINDS, default="random_lines")
    p.add_argument("--missing", type=float, default=0.5); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="mask.png"); p.set_defaults(fn=cmd_mask)

    p = sp.add_parser("reconstruct")
    p.add_argument("image"); p.add_argument("--mask")
    p.add_argument("--modality", default="auto", choices=["auto", "spm", "sicm", "stem"])
    p.add_argument("--method", default="gp", choices=["gp", "linear", "normconv", "bpfa"])
    p.add_argument("--samples", type=int, default=16); p.add_argument("--prior")
    p.add_argument("--no-calib", action="store_true"); p.add_argument("--bpfa-state")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default="results")
    p.set_defaults(fn=cmd_reconstruct)

    p = sp.add_parser("evaluate")
    p.add_argument("gt"); p.add_argument("pred"); p.add_argument("--mask", required=True)
    p.add_argument("--std"); p.add_argument("--samples")
    p.add_argument("--modality", default="spm"); p.set_defaults(fn=cmd_evaluate)

    p = sp.add_parser("plan-next")
    p.add_argument("frames"); p.add_argument("--masks")
    p.add_argument("--budget", type=float, default=None, help="fraction of lines to skip")
    p.add_argument("--tol", type=float, default=None, help="max predicted RMSE of a skipped line")
    p.add_argument("--max-run", type=int, default=None); p.add_argument("--modality", default="auto")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--out", default="next_scan_lines.npy"); p.add_argument("--mask-out")
    p.set_defaults(fn=cmd_plan_next)

    p = sp.add_parser("simulate")
    p.add_argument("stack"); p.add_argument("--budget", type=float, default=0.5)
    p.add_argument("--strategy", default="predictive", choices=["predictive", "regular", "random", "oracle"])
    p.add_argument("--modality", default="auto"); p.add_argument("--samples", type=int, default=8)
    p.set_defaults(fn=cmd_simulate)

    p = sp.add_parser("train-bpfa")
    p.add_argument("train_dir"); p.add_argument("--patch", type=int, default=8)
    p.add_argument("--k", type=int, default=128); p.add_argument("--iters", type=int, default=150)
    p.add_argument("--out", default="bpfa_state.npz"); p.set_defaults(fn=cmd_train_bpfa)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
