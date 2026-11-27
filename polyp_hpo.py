#!/usr/bin/env python3
"""
Unified Kvasir-SEG hyperparameter-optimisation runner (GPU).

Merges the five Kaggle/TPU notebooks (Baseline, Grid_Srearch, Random_Search,
HHO, WOA) into one script with identical data, model, loss, metrics and
logging for every method, plus:
  * --pretrained 1/0     ImageNet ResNet-34 encoder vs. training from scratch
  * --seeds              final 40-epoch model retrained with several seeds
  * --protocol holdout   search/model-selection on an inner validation split,
                         final numbers on a held-out test split (default)
    --protocol paper     exactly the notebooks' protocol (search, epoch
                         selection and reporting all on the val split)
  * per-image AND batch-averaged (notebook-style) metrics
  * AMP on CUDA, wall-clock timing, JSON result file per run

Example (one GPU):
  python polyp_hpo.py --method woa --pretrained 1 --gpu 0 \
      --data-root /path/to/Kvasir-SEG --out runs
"""
import argparse, copy, csv, gc, itertools, json, os, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp

cv2.setNumThreads(0)

# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True,
                   choices=["baseline", "grid", "random", "woa", "hho"])
    p.add_argument("--pretrained", type=int, default=1, choices=[0, 1],
                   help="1 = ImageNet ResNet-34 encoder, 0 = random init")
    p.add_argument("--data-root", required=True,
                   help="folder containing images/ and masks/ (and optionally train.txt, val.txt)")
    p.add_argument("--out", default="runs")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index (-1 = CPU)")
    p.add_argument("--protocol", default="holdout", choices=["holdout", "paper"])
    p.add_argument("--space", default="original", choices=["original", "paper"],
                   help="original = ranges used in the notebooks (linear); "
                        "paper = ranges written in the paper (log-scale lr/wd)")
    p.add_argument("--search-seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="seeds for the final full-training runs")
    p.add_argument("--proxy-epochs", type=int, default=6)
    p.add_argument("--final-epochs", type=int, default=40)
    p.add_argument("--budget", type=int, default=92, help="evaluations for grid/random")
    p.add_argument("--pop", type=int, default=10, help="population for WOA/HHO")
    p.add_argument("--iters", type=int, default=4, help="iterations (mealpy epochs) for WOA/HHO")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--save-models", type=int, default=1, choices=[0, 1])
    p.add_argument("--limit", type=int, default=0, help="debug: use only N images per split")
    return p.parse_args()

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def worker_init(wid):
    s = torch.initial_seed() % 2**32
    np.random.seed(s + wid); random.seed(s + wid)

# ----------------------------------------------------------------------------
# Data  (same as notebooks)
# ----------------------------------------------------------------------------
class KvasirDataset(Dataset):
    def __init__(self, names, img_dir, mask_dir, transform=None):
        self.names, self.img_dir, self.mask_dir, self.transform = names, img_dir, mask_dir, transform
    def __len__(self): return len(self.names)
    def __getitem__(self, i):
        n = self.names[i]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, n)), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(os.path.join(self.mask_dir, n), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        if self.transform:
            a = self.transform(image=img, mask=mask); img, mask = a["image"], a["mask"]
        return img, mask.unsqueeze(0)

def read_list(path):
    files = [l.strip() for l in open(path) if l.strip()]
    return [f if f.endswith((".jpg", ".png")) else f + ".jpg" for f in files]

def find_dirs(root):
    root = Path(root)
    for cand in [root, root / "Kvasir-SEG", root / "Kvasir-SEG" / "Kvasir-SEG"]:
        if (cand / "images").is_dir() and (cand / "masks").is_dir():
            return cand
    sys.exit(f"Could not find images/ and masks/ under {root}")

def make_splits(root, protocol, limit):
    d = find_dirs(root)
    txt_dir = next((p for p in [Path(root), d, d.parent] if (p / "train.txt").exists()), None)
    if txt_dir is not None:
        train_f, val_f = read_list(txt_dir / "train.txt"), read_list(txt_dir / "val.txt")
        src = f"{txt_dir}/train.txt + val.txt"
    else:  # no official lists: deterministic 88/12 split (= 880/120 for Kvasir-SEG)
        allf = sorted(os.listdir(d / "images"))
        rng = random.Random(2020); rng.shuffle(allf)
        k = round(0.88 * len(allf))
        train_f, val_f = sorted(allf[:k]), sorted(allf[k:])
        src = f"generated {k}/{len(allf)-k} split (seed 2020)"
    if protocol == "paper":
        # notebooks: search + epoch selection + reported numbers all on val
        tr, sel, te = train_f, val_f, val_f
    else:
        # holdout: 10% of train becomes the search / model-selection set,
        # official val is never touched until the final test evaluation
        tf = sorted(train_f); rng = random.Random(42); rng.shuffle(tf)
        k = max(1, round(0.1 * len(tf)))
        tr, sel, te = sorted(tf[k:]), sorted(tf[:k]), val_f
    if limit:
        tr, sel, te = tr[:limit], sel[:max(2, limit // 4)], te[:max(2, limit // 4)]
    return str(d / "images"), str(d / "masks"), tr, sel, te, src

def val_tf(sz):
    return A.Compose([A.Resize(sz, sz), A.CLAHE(p=1.0), A.Normalize(), ToTensorV2()])

def train_tf(sz, p):
    return A.Compose([
        A.Resize(sz, sz), A.CLAHE(p=1.0),
        A.HorizontalFlip(p=p), A.VerticalFlip(p=p), A.RandomRotate90(p=p),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.0625, 0.0625), rotate=(-45, 45), p=p),
        A.Normalize(), ToTensorV2()])

# ----------------------------------------------------------------------------
# Loss & metrics (loss identical to notebooks)
# ----------------------------------------------------------------------------
class FocalDiceLoss(nn.Module):
    """focal_weight * Focal(alpha=0.25, gamma) + (1 - focal_weight) * Dice"""
    def __init__(self, focal_weight=0.5, gamma=2.0, alpha=0.25):
        super().__init__(); self.w, self.g, self.a = focal_weight, gamma, alpha
    def forward(self, logits, t):
        logits = logits.float()
        p = torch.sigmoid(logits); s = 1e-5
        dice = 1 - (2 * (p * t).sum() + s) / (p.sum() + t.sum() + s)
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        focal = self.a * (1 - torch.exp(-bce)) ** self.g * bce
        return self.w * focal.mean() + (1 - self.w) * dice

class Meter:
    """Collects per-image confusion counts; reports per-image means and
    notebook-style batch-averaged micro metrics."""
    def __init__(self): self.per_img = []; self.batches = []
    def add(self, logits, t):
        p = (torch.sigmoid(logits.float()) > 0.5).float()
        dims = (1, 2, 3)
        tp = (p * t).sum(dims); fp = (p * (1 - t)).sum(dims)
        fn = ((1 - p) * t).sum(dims); tn = ((1 - p) * (1 - t)).sum(dims)
        self.per_img.append(torch.stack([tp, fp, fn, tn], 1).cpu())
        self.batches.append(torch.stack([tp.sum(), fp.sum(), fn.sum(), tn.sum()]).cpu())
    @staticmethod
    def _m(tp, fp, fn, tn, s=1e-5):
        return dict(precision=(tp + s) / (tp + fp + s), recall=(tp + s) / (tp + fn + s),
                    dice=(2 * tp + s) / (2 * tp + fp + fn + s), iou=(tp + s) / (tp + fp + fn + s),
                    acc=(tp + tn + s) / (tp + tn + fp + fn + s))
    def result(self):
        c = torch.cat(self.per_img).double()
        pi = {k: v.mean().item() for k, v in self._m(*c.T).items()}
        b = torch.stack(self.batches).double()
        nb = {k: v.mean().item() for k, v in self._m(*b.T).items()}
        out = {f"img_{k}": v for k, v in pi.items()}
        out.update({f"nb_{k}": v for k, v in nb.items()})   # notebook-style
        return out

# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
class Runner:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device(f"cuda:{a.gpu}" if a.gpu >= 0 and torch.cuda.is_available() else "cpu")
        self.amp = (self.dev.type == "cuda") and not a.no_amp
        torch.backends.cudnn.benchmark = True
        self.img_dir, self.mask_dir, self.tr, self.sel, self.te, self.split_src = \
            make_splits(a.data_root, a.protocol, a.limit)
        tag = f"{a.method}_{'pre' if a.pretrained else 'scratch'}_{a.protocol}"
        self.dir = Path(a.out) / tag; self.dir.mkdir(parents=True, exist_ok=True)
        self.csv = self.dir / "epoch_log.csv"
        with open(self.csv, "w", newline="") as f:
            csv.writer(f).writerow(["Phase", "Eval_ID", "Seed", "Epoch", "LR", "Weight_Decay",
                                    "Focal_Weight", "Gamma", "Aug_Prob", "Train_Loss",
                                    "Sel_Dice_img", "Sel_IoU_img", "Sel_Dice_nb", "Sel_IoU_nb",
                                    "Epoch_Time_s"])
        pin = self.dev.type == "cuda"
        self.loader_kw = dict(num_workers=a.workers, pin_memory=pin,
                              persistent_workers=a.workers > 0, worker_init_fn=worker_init)
        self.sel_loader = DataLoader(KvasirDataset(self.sel, self.img_dir, self.mask_dir, val_tf(a.img_size)),
                                     batch_size=16, shuffle=False, **self.loader_kw)
        self.test_loader = DataLoader(KvasirDataset(self.te, self.img_dir, self.mask_dir, val_tf(a.img_size)),
                                      batch_size=16, shuffle=False, **self.loader_kw)
        self.n_evals = 0
        print(f"[{tag}] device={self.dev} amp={self.amp} split={self.split_src} "
              f"train/sel/test={len(self.tr)}/{len(self.sel)}/{len(self.te)}", flush=True)

    def build(self):
        return smp.Unet(encoder_name="resnet34",
                        encoder_weights="imagenet" if self.a.pretrained else None,
                        in_channels=3, classes=1).to(self.dev)

    @torch.no_grad()
    def evaluate(self, model, loader):
        model.eval(); m = Meter()
        for x, y in loader:
            x, y = x.to(self.dev, non_blocking=True), y.to(self.dev, non_blocking=True)
            with torch.autocast(self.dev.type, enabled=self.amp):
                m.add(model(x), y)
        return m.result()

    def train(self, lr, wd, fw, gamma, aug, epochs, seed, phase, eval_id):
        set_seed(seed)
        model = self.build()
        g = torch.Generator(); g.manual_seed(seed)
        tl = DataLoader(KvasirDataset(self.tr, self.img_dir, self.mask_dir, train_tf(self.a.img_size, aug)),
                        batch_size=self.a.batch_size, shuffle=True, drop_last=True, generator=g,
                        **{k: v for k, v in self.loader_kw.items() if k != "persistent_workers"})
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        crit = FocalDiceLoss(fw, gamma)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        best, best_state, best_ep = -1.0, None, 0
        for ep in range(epochs):
            t0 = time.time(); model.train(); tot = torch.zeros((), device=self.dev)
            for x, y in tl:
                x, y = x.to(self.dev, non_blocking=True), y.to(self.dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.dev.type, enabled=self.amp):
                    out = model(x)
                loss = crit(out, y)
                if not torch.isfinite(loss):
                    break
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tot += loss.detach()
            tr_loss = (tot / max(1, len(tl))).item()
            r = self.evaluate(model, self.sel_loader)
            with open(self.csv, "a", newline="") as f:
                csv.writer(f).writerow([phase, eval_id, seed, ep + 1, f"{lr:.6g}", f"{wd:.6g}", f"{fw:.4f}",
                                        f"{gamma:.4f}", f"{aug:.4f}", f"{tr_loss:.6f}",
                                        f"{r['img_dice']:.4f}", f"{r['img_iou']:.4f}",
                                        f"{r['nb_dice']:.4f}", f"{r['nb_iou']:.4f}", f"{time.time()-t0:.1f}"])
            if r["nb_dice"] > best:   # selection metric = notebooks' Val_F1_Dice
                best, best_ep = r["nb_dice"], ep + 1
                if phase != "Search":
                    best_state = copy.deepcopy(model.state_dict())
            if not np.isfinite(tr_loss):
                break
        del model, opt, tl; gc.collect()
        if self.dev.type == "cuda": torch.cuda.empty_cache()
        return best, best_state, best_ep

    def fitness(self, params):
        self.n_evals += 1
        lr, wd, fw, g, aug = params
        d, _, _ = self.train(lr, wd, fw, g, aug, self.a.proxy_epochs, self.a.search_seed,
                             "Search", self.n_evals)
        print(f"  eval {self.n_evals:3d} | lr={lr:.2e} wd={wd:.2e} fw={fw:.2f} g={g:.2f} "
              f"aug={aug:.2f} -> dice {d:.4f}", flush=True)
        return d

# ----------------------------------------------------------------------------
# Search spaces (names: lr, weight_decay, focal_weight, gamma, aug_prob)
# ----------------------------------------------------------------------------
def space(kind):
    if kind == "original":   # exactly the notebooks
        return dict(lb=[1e-5, 1e-6, 0.10, 1.0, 0.10], ub=[1e-2, 1e-1, 0.90, 3.0, 0.90], log=[False] * 5)
    return dict(lb=[1e-5, 1e-6, 0.10, 1.0, 0.0], ub=[1e-2, 1e-3, 0.90, 5.0, 1.0],
                log=[True, True, False, False, False])

def decode(x, sp):
    return [float(10 ** v) if lg else float(v) for v, lg in zip(x, sp["log"])]

def encode_bounds(sp):
    lb = [np.log10(l) if lg else l for l, lg in zip(sp["lb"], sp["log"])]
    ub = [np.log10(u) if lg else u for u, lg in zip(sp["ub"], sp["log"])]
    return lb, ub

BASELINE = (1e-4, 1e-4, 0.5, 2.0, 0.5)
GRID = dict(lr=[1e-4, 5e-4, 1e-3], weight_decay=[1e-4, 1e-2], focal_weight=[0.25, 0.75],
            gamma=[1.5, 2.5], aug_prob=[0.25, 0.50, 0.75, 0.90])

def run_search(R, a):
    sp = space(a.space)
    hist = []
    def f(params):
        d = R.fitness(params); hist.append((list(params), d)); return d
    if a.method == "baseline":
        return list(BASELINE), hist
    if a.method == "grid":
        combos = list(itertools.product(*GRID.values()))
        random.Random(a.search_seed).shuffle(combos)
        for c in combos[:a.budget]: f(c)
    elif a.method == "random":
        rng = random.Random(a.search_seed)
        for _ in range(a.budget):
            x = [rng.uniform(l, u) for l, u in zip(*encode_bounds(sp))]
            f(decode(x, sp))
    else:
        from mealpy import FloatVar
        from mealpy.swarm_based import WOA, HHO
        lb, ub = encode_bounds(sp)
        prob = {"bounds": FloatVar(lb=lb, ub=ub, name="hp"),
                "obj_func": lambda x: -f(decode(x, sp)), "minmax": "min", "log_to": None}
        algo = (WOA.OriginalWOA if a.method == "woa" else HHO.OriginalHHO)(epoch=a.iters, pop_size=a.pop)
        algo.solve(prob, seed=a.search_seed)
    best = max(hist, key=lambda h: h[1])
    return best[0], hist

# ----------------------------------------------------------------------------
def main():
    a = get_args()
    R = Runner(a)
    t0 = time.time()
    print(f"== search: {a.method} (proxy {a.proxy_epochs} ep) ==", flush=True)
    best_p, hist = run_search(R, a)
    t_search = time.time() - t0
    print(f"best params: {best_p}  (search {t_search/3600:.2f} h, {R.n_evals} evals)", flush=True)

    finals = []
    for s in a.seeds:
        t1 = time.time()
        sel_d, state, ep = R.train(*best_p, epochs=a.final_epochs, seed=s, phase="Final", eval_id="Final")
        model = R.build(); model.load_state_dict(state)
        test = R.evaluate(model, R.test_loader)
        rec = dict(seed=s, best_epoch=ep, sel_dice_nb=sel_d, train_time_s=time.time() - t1, **test)
        finals.append(rec)
        print(f"  seed {s}: best ep {ep}  test dice(img)={test['img_dice']:.4f} iou(img)={test['img_iou']:.4f} "
              f"| dice(nb)={test['nb_dice']:.4f} iou(nb)={test['nb_iou']:.4f}", flush=True)
        if a.save_models:
            torch.save(state, R.dir / f"model_seed{s}.pth")
        del model, state; gc.collect()

    keys = [k for k in finals[0] if k.startswith(("img_", "nb_"))]
    summary = {k: [float(np.mean([f[k] for f in finals])), float(np.std([f[k] for f in finals]))] for k in keys}
    out = dict(method=a.method, pretrained=a.pretrained, protocol=a.protocol, space=a.space,
               split=R.split_src, n_train=len(R.tr), n_sel=len(R.sel), n_test=len(R.te),
               best_params=dict(zip(["lr", "weight_decay", "focal_weight", "gamma", "aug_prob"], best_p)),
               n_evals=R.n_evals, search_time_s=t_search, total_time_s=time.time() - t0,
               finals=finals, summary_mean_std=summary,
               search_history=[dict(params=p, dice=d) for p, d in hist])
    json.dump(out, open(R.dir / "result.json", "w"), indent=2)
    print(f"== done: {R.dir/'result.json'}  test dice(img) "
          f"{summary['img_dice'][0]:.4f} ± {summary['img_dice'][1]:.4f}", flush=True)

if __name__ == "__main__":
    main()
