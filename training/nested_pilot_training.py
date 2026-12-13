import os, sys, time, json, zipfile, subprocess, warnings
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

warnings.filterwarnings("ignore")

ARCH = "smallcnn"
QUICK_TEST = False
DATASETS = ["kvasir", "malaria", "pcam"]
FRACTIONS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
PILOT_LIMITS = [0.02, 0.05, 0.10, 0.20]
CHAINS = 6
REPS = 3
TARGETS = {0.50: 4, 1.00: 4}
EPOCHS, MIN_STEPS, BATCH = 20, 200, 256
DISPLAY_IMAGES = 600
SEED = 7031
if QUICK_TEST:
    DATASETS = ["kvasir"]
    CHAINS, REPS, TARGETS, EPOCHS, MIN_STEPS, DISPLAY_IMAGES = 2, 2, {0.50: 2, 1.00: 2}, 3, 30, 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLS = ["dataset", "arch", "kind", "frac", "n", "chain", "rep", "seed",
        "val_acc", "val_bal_acc", "val_auc", "val_ece", "test_acc", "test_bal_acc", "test_auc", "test_ece", "seconds"]


def get_out_dir():
    name = f"external_nested_pilot_v1_{ARCH}" + ("_quicktest" if QUICK_TEST else "")
    try:
        from google.colab import drive
        in_colab = True
    except Exception:
        in_colab = False
    if in_colab:
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        if not os.path.isdir("/content/drive/MyDrive"):
            raise SystemExit("STOPPED: Google Drive is not mounted, so nothing would be saved. Mount Drive and run again.")
        out = "/content/drive/MyDrive/" + name
    else:
        out = os.environ.get("NESTED_OUT", name + "_out")
    for sub in ("data", "preds"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    return out



SPLIT_SEED = 20261211
LABELS = {"pcam": {"0": "no metastasis", "1": "metastasis"},
          "malaria": {"0": "parasitized", "1": "uninfected"},
          "kvasir": {}}


def _pip(*pk):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pk], check=False)


def _resize(img):
    from PIL import Image
    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    return np.asarray(im.convert("RGB").resize((28, 28), Image.BICUBIC), dtype=np.uint8)


def _split(y, seed, frac=(0.7, 0.1, 0.2)):
    rng = np.random.default_rng(seed); parts = ([], [], [])
    for c in np.unique(y):
        i = np.flatnonzero(y == c); rng.shuffle(i); a = int(round(frac[0] * len(i))); b = a + int(round(frac[1] * len(i)))
        parts[0].extend(i[:a]); parts[1].extend(i[a:b]); parts[2].extend(i[b:])
    return [np.sort(np.array(p, dtype=np.int64)) for p in parts]


def _download(url, path):
    import requests
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(path + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    os.replace(path + ".part", path)


def _folder_images(zip_path, data_dir, flag):
    from PIL import Image
    z = zipfile.ZipFile(zip_path); files = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")) and "__MACOSX" not in n]
    cls = sorted({n.split("/")[-2] for n in files}); X = np.zeros((len(files), 28, 28, 3), np.uint8); Y = np.zeros(len(files), np.int64)
    for i, n in enumerate(sorted(files)):
        with z.open(n) as fh:
            X[i] = _resize(Image.open(fh)); Y[i] = cls.index(n.split("/")[-2])
        if i % 5000 == 0:
            print(f"    {flag}: {i} of {len(files)} images read", flush=True)
    return X, Y, cls


def fetch_dataset(flag, data_dir):
    path = os.path.join(data_dir, flag + ".npz")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return path
    out = {}
    if flag == "kvasir":
        zp = os.path.join(data_dir, "kvasir-dataset-v2.zip")
        if not os.path.exists(zp):
            _download("https://datasets.simula.no/downloads/kvasir/kvasir-dataset-v2.zip", zp)
        X, Y, cls = _folder_images(zp, data_dir, flag); LABELS["kvasir"] = {str(i): c for i, c in enumerate(cls)}
        tr, va, te = _split(Y, SPLIT_SEED)
        for s, idx in (("train", tr), ("val", va), ("test", te)):
            out[s + "_images"] = X[idx]; out[s + "_labels"] = Y[idx]
    elif flag == "malaria":
        zp = os.path.join(data_dir, "cell_images.zip")
        if not os.path.exists(zp):
            _download("https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip", zp)
        X, Y, cls = _folder_images(zp, data_dir, flag); LABELS["malaria"] = {str(i): c for i, c in enumerate(cls)}
        tr, va, te = _split(Y, SPLIT_SEED + 1)
        for s, idx in (("train", tr), ("val", va), ("test", te)):
            out[s + "_images"] = X[idx]; out[s + "_labels"] = Y[idx]
    elif flag == "pcam":
        import tensorflow_datasets as tfds, tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        for s, tsplit in (("train", "train"), ("val", "validation"), ("test", "test")):
            ds = tfds.load("patch_camelyon", split=tsplit, as_supervised=True, data_dir=os.path.join(data_dir, "tfds"))
            ds = ds.map(lambda x, y: (tf.cast(tf.clip_by_value(tf.round(tf.image.resize(x, (28, 28), method="bicubic")), 0, 255), tf.uint8), y)).batch(4096)
            xs, ys = [], []
            for xb, yb in tfds.as_numpy(ds):
                xs.append(xb); ys.append(yb)
            out[s + "_images"] = np.concatenate(xs); out[s + "_labels"] = np.concatenate(ys).astype(np.int64)
            print(f"    pcam {s}: {len(out[s + '_labels'])} images", flush=True)
    else:
        raise SystemExit(f"STOPPED: unknown collection {flag!r}")
    out["class_names"] = np.array([LABELS[flag][str(i)] for i in range(len(LABELS[flag]))])
    np.savez_compressed(path + ".tmp.npz", **out); os.replace(path + ".tmp.npz", path)
    return path


def ensure_medmnist():
    return True


def label_names(flag):
    return LABELS.get(flag, {})


def load_raw(flag, data_dir):
    z = np.load(os.path.join(data_dir, flag + ".npz"))
    if "class_names" in z.files:
        LABELS[flag] = {str(i): str(c) for i, c in enumerate(z["class_names"])}
    return {s: (z[s + "_images"], z[s + "_labels"].reshape(-1).astype(np.int64)) for s in ("train", "val", "test")}


def to_tensor(x):
    x = torch.from_numpy(x.astype(np.float32) / 255.0)
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    return (x - 0.5) / 0.5


def check_all(out_dir):
    data_dir = os.path.join(out_dir, "data"); rows, failed, names = [], [], {}
    ensure_medmnist()
    for flag in DATASETS:
        try:
            fetch_dataset(flag, data_dir); raw = load_raw(flag, data_dir)
            k = int(raw["train"][1].max()) + 1; names[flag] = label_names(flag)
            rows.append({"dataset": flag, "train": len(raw["train"][1]), "val": len(raw["val"][1]), "test": len(raw["test"][1]), "classes": k,
                         "channels": 1 if raw["train"][0].ndim == 3 else 3,
                         "class_counts_train": " ".join(str(int(v)) for v in np.bincount(raw["train"][1], minlength=k))})
            print(f"  {flag}: ok, {rows[-1]['train']} training, {rows[-1]['val']} validation, {rows[-1]['test']} test images, {k} classes", flush=True)
            save_display_pack(flag, raw, out_dir)
        except Exception as e:
            failed.append(flag); print(f"  {flag}: FAILED ({type(e).__name__}: {e})", flush=True)
    if failed:
        print(f"  Skipped {failed}: these could not be downloaded. Please send this printed log; the other collections continue.")
        for f in failed:
            DATASETS.remove(f)
    if not DATASETS:
        raise SystemExit("STOPPED: no collection could be downloaded. Please send this printed log.")
    if all(names.get(f) for f in DATASETS) or not os.path.exists(os.path.join(out_dir, "label_names.json")):
        json.dump(names, open(os.path.join(out_dir, "label_names.json"), "w"), indent=1)
    return pd.DataFrame(rows)


def save_display_pack(flag, raw, out_dir):
    path = os.path.join(out_dir, f"display_{flag}.npz")
    if os.path.exists(path):
        return
    x, y = raw["test"]; k = int(raw["train"][1].max()) + 1; rng = np.random.default_rng(SEED + 5); per = max(1, DISPLAY_IMAGES // k); pick = []
    for c in range(k):
        idx = np.where(y == c)[0]; pick.extend(rng.choice(idx, min(per, len(idx)), replace=False).tolist())
    pick = np.sort(np.array(pick, dtype=np.int64))
    np.savez_compressed(path, images=x[pick], index=pick, y_display=y[pick].astype(np.uint8), y_test=y.astype(np.uint8),
                        y_val=raw["val"][1].astype(np.uint8), y_train=raw["train"][1].astype(np.uint8))



class SmallCNN(nn.Module):
    def __init__(self, in_ch, n_classes):
        super().__init__()
        chans = [in_ch, 32, 64, 128]
        self.convs = nn.ModuleList([nn.Conv2d(chans[i], chans[i + 1], 3, padding=1) for i in range(3)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(c) for c in chans[1:]])
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        for i, (c, b) in enumerate(zip(self.convs, self.bns)):
            x = F.relu(b(c(x)))
            if i < 2:
                x = F.max_pool2d(x, 2)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def make_model(in_ch, n_classes):
    if ARCH == "smallcnn":
        return SmallCNN(in_ch, n_classes)
    if ARCH == "resnet18":
        import torchvision
        m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
        m.conv1 = nn.Conv2d(in_ch, 64, 3, stride=1, padding=1, bias=False); m.maxpool = nn.Identity()
        return m
    raise SystemExit(f"STOPPED: unknown ARCH {ARCH!r}")


def score(model, x, y, n_classes):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    probs = []
    with torch.no_grad():
        for i in range(0, len(y), 4096):
            probs.append(F.softmax(model(x[i:i + 4096]), 1).float().cpu())
    p = torch.cat(probs).numpy(); t = y.cpu().numpy(); pred = p.argmax(1); conf = p.max(1); hit = (pred == t).astype(float)
    auc_c = np.full(n_classes, np.nan, dtype=np.float32)
    for c in range(n_classes):
        pos = (t == c)
        if 0 < pos.sum() < len(t):
            try:
                auc_c[c] = roc_auc_score(pos, p[:, c])
            except Exception:
                pass
    auc = float(auc_c[1]) if n_classes == 2 else float(np.nanmean(auc_c))
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = float(sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean() for b in range(15) if (bins == b).any()))
    return (float(hit.mean()), float(balanced_accuracy_score(t, pred)), auc, ece), auc_c, pred.astype(np.uint8)


def train_and_score(xtr, ytr, xva, yva, xte, yte, n_classes, seed):
    torch.manual_seed(seed)
    model = make_model(xtr.shape[1], n_classes).to(DEVICE)
    n = len(ytr); bs = min(BATCH, n)
    steps = max(MIN_STEPS, int(np.ceil(EPOCHS * n / bs)))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.train(); done = 0; losses = torch.zeros(steps, device=DEVICE)
    while done < steps:
        perm = torch.randperm(n, generator=g).to(xtr.device)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            losses[done] = loss.detach(); done += 1
            if done >= steps:
                break
    model.eval()
    loss_curve = np.array([c.mean() for c in np.array_split(losses.cpu().numpy(), 20)], dtype=np.float32)
    va, va_auc_c, va_pred = score(model, xva, yva, n_classes)
    te, te_auc_c, te_pred = score(model, xte, yte, n_classes)
    return va + te, dict(val_pred=va_pred, test_pred=te_pred, val_auc_c=va_auc_c, test_auc_c=te_auc_c, loss=loss_curve)



def size_of(f, N, n_classes):
    return min(N, max(n_classes * 5, int(round(f * N))))


def subset_plan(flag, d_i, N, n_classes, out_dir):
    path = os.path.join(out_dir, f"subsets_{flag}.npz")
    if os.path.exists(path):
        z = np.load(path); return {k: z[k] for k in z.files}
    rng = np.random.default_rng(SEED + 1000 * d_i); plan = {}
    plan["chain_perm"] = np.stack([rng.permutation(N) for _ in range(CHAINS)]).astype(np.int32)
    for c in range(CHAINS):
        for fi, f in enumerate(FRACTIONS[:-1]):
            n = size_of(f, N, n_classes); pool = plan["chain_perm"][c][:size_of(FRACTIONS[fi + 1], N, n_classes)]
            for r in range(REPS):
                plan[f"sub_{fi}_{c}_{r}"] = np.sort(rng.choice(pool, n, replace=False)).astype(np.int32)
    for r in range(TARGETS[0.50]):
        plan[f"half_{r}"] = np.sort(rng.choice(N, int(round(0.5 * N)), replace=False)).astype(np.int32)
    np.savez_compressed(path, **plan)
    return plan


def run_list():
    todo = [("top", f, c, r) for c in range(CHAINS) for f in PILOT_LIMITS for r in range(REPS)]
    todo += [("sub", f, c, r) for c in range(CHAINS) for f in FRACTIONS[:-1] for r in range(REPS)]
    todo += [("target", f, -1, r) for f, k in TARGETS.items() for r in range(k)]
    return todo


def pred_path(out_dir, flag, kind, f, c, r):
    return os.path.join(out_dir, "preds", f"{flag}__{kind}_{f:g}_{c}_{r}.npz")


def consolidate(out_dir, flag):
    path = os.path.join(out_dir, f"preds_{flag}.npz")
    if os.path.exists(path):
        return
    keys, parts = [], {k: [] for k in ("val_pred", "test_pred", "val_auc_c", "test_auc_c", "loss")}
    for kind, f, c, r in run_list():
        z = np.load(pred_path(out_dir, flag, kind, f, c, r)); keys.append(f"{kind}_{f:g}_{c}_{r}")
        for k in parts:
            parts[k].append(z[k])
    np.savez_compressed(path, run_key=np.array(keys), **{k: np.stack(v) for k, v in parts.items()})
    for kind, f, c, r in run_list():
        try:
            os.remove(pred_path(out_dir, flag, kind, f, c, r))
        except OSError:
            pass


def run_all(out_dir):
    path = os.path.join(out_dir, "runs_v3.csv")
    runs = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=COLS)
    have = set(zip(runs["dataset"], runs["kind"], runs["frac"].astype(float).round(4), runs["chain"].astype(int), runs["rep"].astype(int)))
    t_all = time.time(); total = len(run_list()) * len(DATASETS); finished = len(runs[runs["dataset"].isin(DATASETS)])
    for d_i, flag in enumerate(DATASETS):
        todo = [t for t in run_list() if (flag, t[0], round(t[1], 4), t[2], t[3]) not in have]
        if not todo:
            consolidate(out_dir, flag); print(f"  {flag}: already complete"); continue
        raw = load_raw(flag, os.path.join(out_dir, "data"))
        n_classes = int(raw["train"][1].max()) + 1; N = len(raw["train"][1])
        plan = subset_plan(flag, d_i, N, n_classes, out_dir)
        xtr, xva, xte = [to_tensor(raw[s][0]).to(DEVICE) for s in ("train", "val", "test")]
        ytr, yva, yte = [torch.from_numpy(raw[s][1]).to(DEVICE) for s in ("train", "val", "test")]
        t_ds = time.time()
        for kind, f, c, r in todo:
            if kind == "top":
                idx = np.sort(plan["chain_perm"][c][:size_of(f, N, n_classes)]); seed = SEED + 100000 * d_i + 1000 * c + 10 * FRACTIONS.index(f) + r
            elif kind == "sub":
                idx = plan[f"sub_{FRACTIONS.index(f)}_{c}_{r}"]; seed = SEED + 100000 * d_i + 40000 + 1000 * c + 10 * FRACTIONS.index(f) + r
            elif f < 1.0:
                idx = plan[f"half_{r}"]; seed = SEED + 100000 * d_i + 90000 + r
            else:
                idx = np.arange(N); seed = SEED + 100000 * d_i + 95000 + r
            ti = torch.from_numpy(np.asarray(idx, dtype=np.int64)).to(DEVICE); t0 = time.time()
            res, extra = train_and_score(xtr[ti], ytr[ti], xva, yva, xte, yte, n_classes, seed)
            np.savez_compressed(pred_path(out_dir, flag, kind, f, c, r), **extra)
            row = dict(zip(COLS, [flag, ARCH, kind, f, len(idx), c, r, seed, *res, round(time.time() - t0, 1)]))
            runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True); runs.to_csv(path, index=False); finished += 1
        consolidate(out_dir, flag)
        el = (time.time() - t_all) / 60; left = total - finished
        print(f"  {flag}: {len(todo)} runs in {(time.time() - t_ds) / 60:.1f} min. Done {finished} of {total} runs, {el:.0f} min this session, {left} runs left", flush=True)
        del xtr, ytr, xva, yva, xte, yte
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return runs



def pack(out_dir):
    core = os.path.join(out_dir, f"external_v1_{ARCH}_results_core.zip"); preds = os.path.join(out_dir, f"external_v1_{ARCH}_results_predictions.zip")
    with zipfile.ZipFile(core, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(out_dir)):
            if f in ("runs_v3.csv", "datasets.csv", "label_names.json", "run_info.json") or f.startswith("display_"):
                z.write(os.path.join(out_dir, f), f)
    with zipfile.ZipFile(preds, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(os.listdir(out_dir)):
            if f.startswith("preds_") and f.endswith(".npz"):
                z.write(os.path.join(out_dir, f), f)
    for p in (core, preds):
        print(f"  {os.path.basename(p)}: {os.path.getsize(p) / 1e6:.1f} MB")
    try:
        from google.colab import files
        files.download(core); files.download(preds)
    except Exception:
        pass
    return core, preds



def main():
    out_dir = get_out_dir()
    print(f"Network: {ARCH}. Device: {DEVICE}. Results folder: {out_dir}")
    if DEVICE != "cuda" and not QUICK_TEST:
        raise SystemExit("STOPPED: no GPU. In Colab choose Runtime > Change runtime type > GPU, then run again.")
    print("Stage 0: data"); info = check_all(out_dir); info.to_csv(os.path.join(out_dir, "datasets.csv"), index=False)
    per = len(run_list())
    print(f"Stage 1-2: {per} runs per dataset, {per * len(DATASETS)} in all")
    runs = run_all(out_dir)
    expected = per * len(DATASETS); got = len(runs[runs["dataset"].isin(DATASETS)])
    json.dump({"arch": ARCH, "chains": CHAINS, "reps": REPS, "fractions": FRACTIONS, "pilot_limits": PILOT_LIMITS, "targets": {str(k): v for k, v in TARGETS.items()},
               "epochs": EPOCHS, "min_steps": MIN_STEPS, "batch": BATCH, "seed": SEED, "runs": int(got), "expected": int(expected)}, open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
    print(f"\nFinished: {got} of {expected} runs saved in {out_dir}")
    s = runs[runs["kind"] == "target"].groupby(["dataset", "frac"])[["val_acc", "test_acc", "test_auc"]].mean().round(3)
    print(s.to_string())
    if got == expected:
        print("\nStage 3: packing"); pack(out_dir)
        print("\nSend back the two zip files (results_core and results_predictions). They are also in the Drive folder above.")
    else:
        print("\nNot all runs are done. Run all cells again to continue.")


if __name__ == "__main__":
    main()
