#!/usr/bin/env python3
"""
Builds every paper figure from finished runs/ (no retraining).

  python make_figures.py --data-root $D            # all figures, GPU 0
  python make_figures.py --data-root $D --no-models # only CSV/JSON-based plots (fast, no GPU)

Output: figures/*.pdf (vector, for LaTeX) + figures/*.png (300 dpi) + figures/tables.tex

From logs (fast):
  convergence_<enc>      validation Dice per epoch of the 40-epoch runs (mean ± std over seeds)
  train_loss_<enc>       training loss of the 40-epoch runs
  search_trajectory_<enc> proxy fitness per evaluation + best-so-far, per search method
  proxy_boxplot_<enc>    distribution of 6-epoch proxy Dice per method
  hparam_scatter_<enc>   each hyperparameter vs proxy Dice
  hparam_corr_<enc>      correlation heatmap of hyperparameters and proxy Dice
  radar_<enc>            test Precision/Recall/Dice/IoU/Accuracy per method
  pre_vs_scratch         test Dice and IoU, pretrained vs scratch, per method (mean ± std)
  runtime                wall-clock hours and evaluations per method
From saved models (needs --data-root, uses GPU if available):
  confusion_<enc>        pixel-level confusion matrices on the test set (seed-0 model)
  qualitative_<enc>      image / ground truth / prediction / Grad-CAM, all methods
"""
import argparse, csv, glob, json, os, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METHODS = ["baseline", "grid", "random", "hho", "woa"]
NAME = {"baseline": "Baseline", "grid": "Grid search", "random": "Random search", "hho": "HHO", "woa": "WOA"}
SHORT = {"baseline": "Baseline", "grid": "Grid", "random": "Random", "hho": "HHO", "woa": "WOA"}
COL = {"baseline": "#7F7F7F", "grid": "#E69F00", "random": "#56B4E9", "hho": "#009E73", "woa": "#D55E00"}
ENC = {"pre": "ImageNet-pretrained", "scratch": "From scratch"}
HP = ["lr", "weight_decay", "focal_weight", "gamma", "aug_prob"]
HP_TEX = {"lr": r"Learning rate $\eta$", "weight_decay": r"Weight decay $\lambda$",
          "focal_weight": r"Focal weight $w$", "gamma": r"Focal $\gamma$", "aug_prob": r"Aug. prob. $P_A$"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
ONE_COL, TWO_COL = 3.5, 7.16

def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig); print("  wrote", name)

# ----------------------------------------------------------------------------
def load_runs(runs_dir, protocol):
    R = {}
    for d in sorted(Path(runs_dir).glob(f"*_{protocol}")):
        m, enc = d.name.split("_")[:2]
        if not (d / "result.json").exists():
            print("  (skip unfinished)", d.name); continue
        res = json.load(open(d / "result.json"))
        rows = list(csv.DictReader(open(d / "epoch_log.csv")))
        R[(m, enc)] = dict(dir=d, res=res, rows=rows)
    if not R:
        sys.exit(f"no finished runs in {runs_dir} for protocol '{protocol}'")
    return R

def encs(R): return [e for e in ["pre", "scratch"] if any(k[1] == e for k in R)]
def meths(R, e, search_only=False):
    return [m for m in METHODS if (m, e) in R and not (search_only and m == "baseline")]

# ----------------------------------------------------------------------------
def fig_curves(R, out):
    for e in encs(R):
        for key, ylabel, name in [("Sel_Dice_img", "Validation Dice", "convergence"),
                                  ("Train_Loss", "Training loss", "train_loss")]:
            fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
            for m in meths(R, e):
                by_seed = defaultdict(list)
                for r in R[(m, e)]["rows"]:
                    if r["Phase"] == "Final":
                        by_seed[r["Seed"]].append(float(r[key]))
                if not by_seed: continue
                n = min(len(v) for v in by_seed.values())
                A = np.array([v[:n] for v in by_seed.values()]); x = np.arange(1, n + 1)
                mu, sd = A.mean(0), A.std(0)
                ax.plot(x, mu, color=COL[m], lw=1.3, label=NAME[m])
                ax.fill_between(x, mu - sd, mu + sd, color=COL[m], alpha=0.15, lw=0)
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel); ax.set_title(ENC[e])
            if key == "Sel_Dice_img":
                lo = min(l.get_ydata()[len(l.get_ydata()) // 4:].min() for l in ax.get_lines())
                ax.set_ylim(max(0, lo - 0.05), None)
            ax.legend(frameon=False, ncol=2)
            save(fig, out, f"{name}_{e}")

def search_hist(R, m, e):
    return R[(m, e)]["res"].get("search_history", [])

def fig_search(R, out):
    for e in encs(R):
        ms = meths(R, e, True)
        if not ms: continue
        fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
        for m in ms:
            d = np.array([h["dice"] for h in search_hist(R, m, e)])
            x = np.arange(1, len(d) + 1)
            ax.scatter(x, d, s=5, color=COL[m], alpha=0.35, lw=0)
            ax.plot(x, np.maximum.accumulate(d), color=COL[m], lw=1.4, label=f"{NAME[m]} (best so far)")
        ax.set_xlabel("Candidate evaluation"); ax.set_ylabel("Proxy validation Dice (6 ep.)")
        ax.set_title(ENC[e]); ax.legend(frameon=False, loc="lower right")
        save(fig, out, f"search_trajectory_{e}")

        fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
        data = [[h["dice"] for h in search_hist(R, m, e)] for m in ms]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                        flierprops=dict(markersize=2, alpha=0.5), medianprops=dict(color="k", lw=1))
        for p, m in zip(bp["boxes"], ms):
            p.set_facecolor(COL[m]); p.set_alpha(0.55)
        for i, (d, m) in enumerate(zip(data, ms), 1):
            ax.scatter(np.random.default_rng(0).normal(i, 0.06, len(d)), d, s=3, color=COL[m], alpha=0.6, lw=0)
        ax.set_xticks(range(1, len(ms) + 1)); ax.set_xticklabels([SHORT[m] for m in ms])
        ax.set_ylabel("Proxy validation Dice (6 ep.)"); ax.set_title(ENC[e])
        save(fig, out, f"proxy_boxplot_{e}")

        allh = [(h["params"], h["dice"], m) for m in ms for h in search_hist(R, m, e)]
        fig, axs = plt.subplots(1, 5, figsize=(TWO_COL, 1.8), sharey=True)
        for j, (ax, hp) in enumerate(zip(axs, HP)):
            for m in ms:
                pts = [(p[j], d) for p, d, mm in allh if mm == m]
                if pts:
                    xs, ys = zip(*pts); ax.scatter(xs, ys, s=5, color=COL[m], alpha=0.6, lw=0, label=NAME[m])
            if hp in ("lr", "weight_decay"): ax.set_xscale("log")
            ax.set_xlabel(HP_TEX[hp])
        axs[0].set_ylabel("Proxy Dice"); axs[-1].legend(frameon=False, fontsize=7, markerscale=2)
        fig.suptitle(ENC[e], y=1.03, fontsize=9)
        save(fig, out, f"hparam_scatter_{e}")

        X = np.array([list(p) + [d] for p, d, _ in allh], float)
        X[:, 0] = np.log10(X[:, 0]); X[:, 1] = np.log10(X[:, 1])
        C = np.corrcoef(X.T); lab = [r"$\log\eta$", r"$\log\lambda$", "$w$", r"$\gamma$", "$P_A$", "Dice"]
        fig, ax = plt.subplots(figsize=(ONE_COL, 2.9))
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
        ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels(lab); ax.set_yticklabels(lab)
        for i in range(6):
            for k in range(6):
                ax.text(k, i, f"{C[i,k]:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if abs(C[i, k]) > 0.6 else "k")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f"{ENC[e]} (all candidates)")
        save(fig, out, f"hparam_corr_{e}")

def ms_(R, m, e, k):
    return R[(m, e)]["res"]["summary_mean_std"][k]

def fig_radar(R, out):
    ks = ["img_precision", "img_recall", "img_dice", "img_iou", "img_acc"]
    lab = ["Precision", "Recall", "Dice", "IoU", "Accuracy"]
    for e in encs(R):
        ms = meths(R, e)
        V = np.array([[ms_(R, m, e, k)[0] for k in ks] for m in ms])
        lo, hi = V.min() - 0.02, V.max() + 0.01
        ang = np.linspace(0, 2 * np.pi, len(ks), endpoint=False).tolist(); ang += ang[:1]
        fig = plt.figure(figsize=(ONE_COL, 3.0)); ax = fig.add_subplot(111, polar=True)
        for m, v in zip(ms, V):
            vv = list(v) + [v[0]]
            ax.plot(ang, vv, color=COL[m], lw=1.3, label=NAME[m]); ax.fill(ang, vv, color=COL[m], alpha=0.06)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels(lab); ax.set_ylim(lo, hi)
        rt = np.linspace(lo, hi, 4)[1:]
        ax.set_yticks(rt); ax.set_yticklabels([f"{t:.2f}" for t in rt], fontsize=6, color="0.4")
        ax.set_rlabel_position(36)
        ax.set_title(ENC[e], pad=14); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
        save(fig, out, f"radar_{e}")

def fig_pre_vs_scratch(R, out):
    es = encs(R)
    MS = [m for m in METHODS if any((m, e) in R for e in es)]
    fig, axs = plt.subplots(1, 2, figsize=(TWO_COL, 2.3))
    for ax, k, t in zip(axs, ["img_dice", "img_iou"], ["Test Dice", "Test IoU"]):
        w = 0.38; x = np.arange(len(MS))
        for i, e in enumerate(es):
            mu = [ms_(R, m, e, k)[0] if (m, e) in R else np.nan for m in MS]
            sd = [ms_(R, m, e, k)[1] if (m, e) in R else 0 for m in MS]
            ax.bar(x + (i - (len(es) - 1) / 2) * w, mu, w, yerr=sd, capsize=2,
                   color=["#4C72B0", "#C44E52"][i], alpha=0.85, label=ENC[e], error_kw=dict(lw=0.8))
        ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MS]); ax.set_ylabel(t)
        ax.set_ylim(0, 1.15); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.legend(frameon=False, loc="upper center", ncol=2)
    save(fig, out, "pre_vs_scratch")

def fig_runtime(R, out):
    es = encs(R)
    MS = [m for m in METHODS if any((m, e) in R for e in es)]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.2)); w = 0.38; x = np.arange(len(MS)); top = 0
    for i, e in enumerate(es):
        h = [R[(m, e)]["res"]["total_time_s"] / 3600 if (m, e) in R else np.nan for m in MS]
        top = max(top, np.nanmax(h))
        b = ax.bar(x + (i - (len(es) - 1) / 2) * w, h, w, color=["#4C72B0", "#C44E52"][i], alpha=0.85, label=ENC[e])
        for bb, m in zip(b, MS):
            if (m, e) in R:
                ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height(), str(R[(m, e)]["res"]["n_evals"]),
                        ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MS]); ax.set_ylim(0, top * 1.35)
    ax.set_ylabel("Wall-clock time (h)"); ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.set_title("Numbers on bars = candidate evaluations", fontsize=8)
    save(fig, out, "runtime")

def tables(R, out):
    L = [r"% Test-set results, mean $\pm$ std over seeds (per-image metrics)",
         r"\begin{tabular}{|l|l|c|c|c|c|c|c|c|}", r"\hline",
         r"\textbf{Encoder} & \textbf{Method} & \textbf{Precision} & \textbf{Recall} & \textbf{Dice} & "
         r"\textbf{IoU} & \textbf{Accuracy} & \textbf{Evals} & \textbf{Time (h)} \\ \hline"]
    for e in encs(R):
        for m in meths(R, e):
            s = R[(m, e)]["res"]
            f = lambda k: f"{ms_(R, m, e, k)[0]:.3f} $\\pm$ {ms_(R, m, e, k)[1]:.3f}"
            L.append(f"{'Pretrained' if e == 'pre' else 'Scratch'} & {NAME[m]} & {f('img_precision')} & "
                     f"{f('img_recall')} & {f('img_dice')} & {f('img_iou')} & {f('img_acc')} & "
                     f"{s['n_evals']} & {s['total_time_s']/3600:.2f} \\\\ \\hline")
    L += [r"\end{tabular}", "", r"% Best hyperparameters found",
          r"\begin{tabular}{|l|l|c|c|c|c|c|}", r"\hline",
          r"\textbf{Encoder} & \textbf{Method} & $\eta$ & $\lambda$ & $w$ & $\gamma$ & $P_A$ \\ \hline"]
    for e in encs(R):
        for m in meths(R, e):
            p = R[(m, e)]["res"]["best_params"]
            L.append(f"{'Pretrained' if e == 'pre' else 'Scratch'} & {NAME[m]} & {p['lr']:.2e} & "
                     f"{p['weight_decay']:.2e} & {p['focal_weight']:.2f} & {p['gamma']:.2f} & {p['aug_prob']:.2f} \\\\ \\hline")
    L.append(r"\end{tabular}")
    (out / "tables.tex").write_text("\n".join(L)); print("  wrote tables.tex")

# ----------------------------------------------------------------------------
# Model-based figures
# ----------------------------------------------------------------------------
def model_figs(R, out, a):
    import cv2, torch
    sys.path.insert(0, str(HERE))
    import polyp_hpo as P
    dev = torch.device(f"cuda:{a.gpu}" if a.gpu >= 0 and torch.cuda.is_available() else "cpu")
    img_dir, mask_dir, _, _, te, _ = P.make_splits(a.data_root, a.protocol, a.limit)
    ds = P.KvasirDataset(te, img_dir, mask_dir, P.val_tf(a.img_size))
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(te), size=min(a.n_examples, len(te)), replace=False).tolist())

    def load(m, e):
        f = R[(m, e)]["dir"] / "model_seed0.pth"
        if not f.exists():
            f = next(iter(sorted(R[(m, e)]["dir"].glob("model_seed*.pth"))), None)
        if f is None: return None
        import segmentation_models_pytorch as smp
        net = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        net.load_state_dict(torch.load(f, map_location="cpu")); return net.to(dev).eval()

    def gradcam(net, x):
        layer = net.decoder.blocks[-2] if hasattr(net.decoder, "blocks") else net.encoder.layer4
        acts, grads = {}, {}
        h1 = layer.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
        h2 = layer.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
        x = x.clone().requires_grad_(True)
        logit = net(x); prob = torch.sigmoid(logit)
        msk = (prob > 0.5).float()
        score = (logit * msk).sum() / msk.sum().clamp(min=1) if msk.sum() > 0 else logit.mean()
        net.zero_grad(); score.backward()
        h1.remove(); h2.remove()
        w = grads["g"].mean((2, 3), keepdim=True)
        cam = torch.relu((w * acts["a"]).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy(); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, msk[0, 0].detach().cpu().numpy()

    for e in encs(R):
        ms = [m for m in meths(R, e) if load(m, e) is not None]
        if not ms:
            print(f"  no saved models for {e}; skipping confusion/qualitative"); continue
        # ---- confusion matrices
        fig, axs = plt.subplots(1, len(ms), figsize=(TWO_COL, 1.75), gridspec_kw=dict(wspace=0.12))
        axs = np.atleast_1d(axs)
        for ax, m in zip(axs, ms):
            net = load(m, e); cm = np.zeros((2, 2))
            with torch.no_grad():
                for x, y in loader:
                    p = (torch.sigmoid(net(x.to(dev))) > 0.5).float().cpu()
                    cm += [[((1 - p) * (1 - y)).sum().item(), (p * (1 - y)).sum().item()],
                           [((1 - p) * y).sum().item(), (p * y).sum().item()]]
            cmn = cm / cm.sum(1, keepdims=True)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
            for i in range(2):
                for k in range(2):
                    ax.text(k, i, f"{cmn[i,k]*100:.1f}%\n({cm[i,k]/1e3:,.0f}k px)", ha="center", va="center",
                            fontsize=6.5, color="w" if cmn[i, k] > 0.5 else "k")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Bg", "Polyp"]); ax.set_yticklabels(["Bg", "Polyp"] if m == ms[0] else [])
            ax.set_title(NAME[m]); ax.set_xlabel("Predicted")
            if m == ms[0]: ax.set_ylabel("True")
            del net
        fig.suptitle(f"Pixel-level confusion matrices on the test set ({ENC[e]})", y=1.06, fontsize=9)
        save(fig, out, f"confusion_{e}")

        # ---- qualitative + Grad-CAM : rows = images, cols = image, GT, then (pred, cam) per method
        nets = {m: load(m, e) for m in ms}
        ncol = 2 + 2 * len(ms)
        fig, axs = plt.subplots(len(pick), ncol, figsize=(TWO_COL, 0.62 * len(pick) * TWO_COL / ncol * 1.6))
        axs = np.atleast_2d(axs)
        for r, idx in enumerate(pick):
            x, y = ds[idx]
            raw = cv2.cvtColor(cv2.imread(os.path.join(img_dir, te[idx])), cv2.COLOR_BGR2RGB)
            raw = cv2.resize(raw, (a.img_size, a.img_size))
            axs[r, 0].imshow(raw); axs[r, 1].imshow(y[0], cmap="gray")
            for j, m in enumerate(ms):
                cam, pred = gradcam(nets[m], x[None].to(dev))
                axs[r, 2 + 2 * j].imshow(pred, cmap="gray")
                axs[r, 3 + 2 * j].imshow(raw); axs[r, 3 + 2 * j].imshow(cam, cmap="jet", alpha=0.45)
                if r == 0:
                    axs[r, 2 + 2 * j].set_title(f"{SHORT[m]}\nmask", fontsize=6)
                    axs[r, 3 + 2 * j].set_title(f"{SHORT[m]}\nGrad-CAM", fontsize=6)
        axs[0, 0].set_title("Image", fontsize=6); axs[0, 1].set_title("Ground\ntruth", fontsize=6)
        for ax in axs.ravel():
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values(): s.set_visible(False)
        fig.subplots_adjust(wspace=0.03, hspace=0.03)
        save(fig, out, f"qualitative_{e}")
        del nets
        if dev.type == "cuda": torch.cuda.empty_cache()

# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--protocol", default="holdout", choices=["holdout", "paper"])
    ap.add_argument("--data-root", help="Kvasir-SEG folder (needed for confusion/qualitative figures)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--n-examples", type=int, default=5)
    ap.add_argument("--no-models", action="store_true", help="skip figures that need the saved models")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = load_runs(a.runs, a.protocol)
    print(f"found {len(R)} finished runs: {sorted(R)}")
    fig_curves(R, out); fig_search(R, out); fig_radar(R, out)
    fig_pre_vs_scratch(R, out); fig_runtime(R, out); tables(R, out)
    if not a.no_models:
        if not a.data_root:
            print("  --data-root not given: skipping confusion matrices and Grad-CAM figures")
        else:
            model_figs(R, out, a)
    print(f"done -> {out}")

if __name__ == "__main__":
    main()
