"""
Training U-Net + ResNet34 pada CubiCasa5K (dataset hasil src.preprocess).

    python -m src.train
    python -m src.train --epochs 1        # uji cepat
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from src.data_loader import class_weights, make_loader
from src.evaluate import evaluate
from src.model import SegLoss, build_model
from src.utils import ROOT, get_device, load_config, set_seed


def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip: float) -> float:
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def plot_history(hist: pd.DataFrame, names, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(hist.epoch, hist.train_loss, label="Train loss")
    ax[0].plot(hist.epoch, hist.val_loss, label="Val loss")
    ax[0].set_xlabel("Epoch"); ax[0].set_title("Loss (CE berbobot + Dice)"); ax[0].legend(); ax[0].grid(alpha=.3)
    for n in names:
        ax[1].plot(hist.epoch, hist[f"iou_{n.lower()}"], label=n, alpha=.75)
    ax[1].plot(hist.epoch, hist.val_miou, "k-", lw=2.5, label="mIoU")
    ax[1].set_ylim(0, 1); ax[1].set_xlabel("Epoch"); ax[1].set_title("Validation IoU"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, names = cfg["train"], cfg["classes"]
    set_seed(t["seed"])
    device = get_device()
    print("Device:", device)

    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")
    w = torch.tensor(class_weights(cfg, len(names)), dtype=torch.float32, device=device)
    print("Class weights:", dict(zip(names, w.cpu().numpy().round(3))))

    model = build_model(cfg).to(device)
    criterion = SegLoss(w).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    s = t["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=s["factor"], patience=s["patience"], min_lr=s["min_lr"])

    model_path = ROOT / cfg["output"]["model_path"]; model_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / cfg["output"]["log_dir"]; log_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = ROOT / cfg["output"]["plot_dir"]; plot_dir.mkdir(parents=True, exist_ok=True)

    best, best_epoch, wait, history = -1.0, 0, 0, []
    max_epochs = args.epochs or t["max_epochs"]
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, t["grad_clip"])
        val = evaluate(model, val_loader, device, len(names), criterion)
        scheduler.step(val["miou"])
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
                        "val_miou": val["miou"], "val_pixel_acc": val["pixel_acc"], "lr": lr,
                        **{f"iou_{n.lower()}": v for n, v in zip(names, val["iou"])}})
        ious = " ".join(f"{n[:4]}={v:.2f}" for n, v in zip(names, val["iou"]))
        print(f"Epoch {epoch:02d}/{max_epochs} | train {train_loss:.3f} | val {val['loss']:.3f} | "
              f"mIoU {val['miou']:.3f} | {ious} | lr {lr:.1e} | {(time.time() - t0) / 60:.1f} min")

        if val["miou"] > best:
            best, best_epoch, wait = val["miou"], epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "best_val_miou": best,
                        "encoder": cfg["model"]["encoder"], "num_classes": len(names),
                        "class_names": names, "eval_scale": t["eval_scale"], "config": cfg}, model_path)
        else:
            wait += 1
            if wait >= t["early_stopping_patience"]:
                print(f"Early stopping di epoch {epoch}")
                break
        pd.DataFrame(history).to_csv(log_dir / "history.csv", index=False)

    hist = pd.DataFrame(history)
    hist.to_csv(log_dir / "history.csv", index=False)
    plot_history(hist, names, plot_dir / "training_curves.png")
    print(f"Best val mIoU {best:.4f} (epoch {best_epoch}) -> {model_path}")


if __name__ == "__main__":
    main()
