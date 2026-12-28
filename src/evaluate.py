"""
Evaluasi model: confusion matrix, IoU, precision, recall, F1 (Dice), pixel accuracy.

    python -m src.evaluate                 # test set, model dari config
    python -m src.evaluate --split val
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.utils import ROOT, load_config, get_device


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Baris = label asli, kolom = prediksi."""
    idx = (target.reshape(-1) * num_classes + pred.reshape(-1)).cpu()
    return torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def metrics_from_cm(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    div = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    precision = div(tp, predicted)
    recall = div(tp, support)
    iou = div(tp, support + predicted - tp)
    f1 = div(2 * tp, support + predicted)
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1,
            "support": support, "miou": float(np.nanmean(iou)),
            "pixel_acc": float(tp.sum() / cm.sum())}


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int, criterion=None) -> dict:
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        if criterion is not None:
            losses.append(criterion(out, y).item())
        cm += confusion_matrix(out.argmax(1), y, num_classes)
    m = metrics_from_cm(cm.numpy())
    m["cm"] = cm.numpy()
    m["loss"] = float(np.mean(losses)) if losses else float("nan")
    return m


def report_table(m: dict, class_names) -> pd.DataFrame:
    df = pd.DataFrame({"class": class_names, "precision": m["precision"], "recall": m["recall"],
                       "f1": m["f1"], "iou": m["iou"], "support_pixels": m["support"].astype(np.int64)})
    w = m["support"] / m["support"].sum()
    df.loc[len(df)] = ["macro avg", np.nanmean(m["precision"]), np.nanmean(m["recall"]),
                       np.nanmean(m["f1"]), m["miou"], int(m["support"].sum())]
    df.loc[len(df)] = ["weighted avg", np.nansum(m["precision"] * w), np.nansum(m["recall"] * w),
                       np.nansum(m["f1"] * w), np.nansum(m["iou"] * w), int(m["support"].sum())]
    return df


def plot_confusion(cm: np.ndarray, class_names, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30)
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label asli"); ax.set_title("Confusion matrix (dinormalisasi)")
    plt.colorbar(im); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def main():
    from src.data_loader import make_loader
    from src.model import load_trained

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = cfg["classes"]
    device = get_device()

    model, ckpt = load_trained(cfg, args.model or ROOT / cfg["output"]["model_path"], device)
    m = evaluate(model, make_loader(cfg, args.split, num_workers=0), device, len(names))

    plot_dir = ROOT / cfg["output"]["plot_dir"]; plot_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / cfg["output"]["log_dir"]; log_dir.mkdir(parents=True, exist_ok=True)
    table = report_table(m, names)
    table.to_csv(log_dir / f"{args.split}_metrics.csv", index=False)
    plot_confusion(m["cm"], names, plot_dir / f"confusion_matrix_{args.split}.png")
    with open(log_dir / f"{args.split}_summary.json", "w") as f:
        json.dump({"epoch": ckpt.get("epoch"), "miou": m["miou"], "pixel_acc": m["pixel_acc"]}, f, indent=2)

    print(f"Model epoch {ckpt.get('epoch')} | {args.split} mIoU {m['miou']:.4f} | pixel acc {m['pixel_acc']:.4f}")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
