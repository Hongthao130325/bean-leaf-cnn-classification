"""Standalone console training, evaluation, visualization, and reporting script for DenseNet121 on iBean.

Can be executed directly without any external project modules:
    python densenet121/train.py
    python densenet121/train.py --epochs 60 --from-scratch
    python densenet121/train.py --pretrained --epochs 20
    python densenet121/train.py --eval-only
"""
import argparse
import json
import os
import random
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MODEL_DIR = Path(__file__).resolve().parent
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EXPECTED_CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
IBEAN_URLS = {
    "train": "https://storage.googleapis.com/ibeans/train.zip",
    "validation": "https://storage.googleapis.com/ibeans/validation.zip",
    "test": "https://storage.googleapis.com/ibeans/test.zip",
}


# ---------------------------------------------------------------------------
# 1. Reproducibility & Dataset
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _has_expected_classes(split_dir: Path) -> bool:
    return split_dir.is_dir() and all((split_dir / cls).is_dir() for cls in EXPECTED_CLASSES)


def _download_from_gcs(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, url in IBEAN_URLS.items():
        split_dir = data_dir / split
        if _has_expected_classes(split_dir):
            continue
        zip_path = data_dir / f"{split}.zip"
        print(f"[dataset] Downloading {split} from {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        tmp_extract = data_dir / f"_tmp_{split}"
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_extract)
        candidate = tmp_extract
        if (tmp_extract / split).is_dir() and _has_expected_classes(tmp_extract / split):
            candidate = tmp_extract / split
        elif not _has_expected_classes(tmp_extract):
            for child in tmp_extract.iterdir():
                if child.is_dir() and _has_expected_classes(child):
                    candidate = child
                    break
        if not _has_expected_classes(candidate):
            raise RuntimeError(f"Could not locate class folders in {zip_path}")
        if split_dir.exists():
            shutil.rmtree(split_dir)
        shutil.move(str(candidate), str(split_dir))
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        if zip_path.exists():
            zip_path.unlink()


def _download_from_huggingface(data_dir: Path) -> None:
    from datasets import load_dataset

    print("[dataset] Falling back to HuggingFace 'AI-Lab-Makerere/beans' ...")
    ds = load_dataset("AI-Lab-Makerere/beans")
    label_names = ds["train"].features["labels"].names
    for split in ["train", "validation", "test"]:
        split_dir = data_dir / split
        for idx, item in enumerate(ds[split]):
            cls_name = label_names[item["labels"]]
            out_dir = split_dir / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            item["image"].save(out_dir / f"{cls_name}_{idx:04d}.jpg")
    print(f"[dataset] Exported HuggingFace dataset -> {data_dir}")


def ensure_ibean_dataset(data_dir: str = "/content/ibean_data") -> Path:
    data_path = Path(data_dir)
    if all(_has_expected_classes(data_path / s) for s in ["train", "validation", "test"]):
        return data_path
    try:
        _download_from_gcs(data_path)
    except Exception as exc:
        print(f"[dataset] GCS download failed ({exc}); using HuggingFace fallback...")
        _download_from_huggingface(data_path)
    return data_path


def get_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 2,
    input_size: int = 224,
    seed: int = 42,
) -> Tuple[Dict[str, DataLoader], Dict[str, datasets.ImageFolder], List[str]]:
    data_path = ensure_ibean_dataset(data_dir)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    ds_dict = {
        "train": datasets.ImageFolder(data_path / "train", transform=train_tf),
        "validation": datasets.ImageFolder(data_path / "validation", transform=eval_tf),
        "test": datasets.ImageFolder(data_path / "test", transform=eval_tf),
    }

    g = torch.Generator()
    g.manual_seed(seed)

    def _seed_worker(worker_id: int) -> None:
        wseed = (seed + worker_id) % (2**32)
        np.random.seed(wseed)
        random.seed(wseed)

    loaders = {
        "train": DataLoader(
            ds_dict["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=_seed_worker,
            generator=g,
        ),
        "validation": DataLoader(
            ds_dict["validation"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            ds_dict["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }
    return loaders, ds_dict, ds_dict["train"].classes


# ---------------------------------------------------------------------------
# 2. DenseNet121 Model
# ---------------------------------------------------------------------------
def build_densenet121(num_classes: int = 3, pretrained: bool = False) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ---------------------------------------------------------------------------
# 3. Training Loops
# ---------------------------------------------------------------------------
def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
    scaler: torch.amp.GradScaler = None,
    grad_clip_norm: float = None,
) -> Tuple[float, float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    total_samples = 0
    all_preds, all_targets = [], []
    use_amp = device.type == "cuda"

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip_norm:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()

            bs = targets.size(0)
            running_loss += loss.item() * bs
            total_samples += bs
            all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

    avg_loss = running_loss / max(total_samples, 1)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    return avg_loss, acc, macro_f1


def train_densenet121(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    config: dict,
    output_dir: Path,
    device: torch.device,
) -> Tuple[List[dict], dict]:
    pretrained = bool(config.get("pretrained", False))
    ckpt_name = config.get(
        "checkpoint_name", "best_model.pt" if pretrained else "best_model_from_scratch.pt"
    )
    ckpt_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / ckpt_name

    criterion = nn.CrossEntropyLoss(label_smoothing=float(config.get("label_smoothing", 0.05)))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = []
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    stopped_early = False
    total_start = time.perf_counter()

    if not pretrained:
        for p in model.parameters():
            p.requires_grad = True
        total_params, trainable_params = count_parameters(model)
        max_epochs = int(config.get("epochs", 60))
        lr_warmup = int(config.get("lr_warmup_epochs", 5))
        base_lr = float(config.get("lr", 1e-3))
        wd = float(config.get("weight_decay", 5e-4))
        patience = int(config.get("early_stopping_patience", 12))

        print(
            f"[densenet121] From-Scratch Training | max_epochs={max_epochs} | "
            f"lr={base_lr} | wd={wd} | patience={patience} | params={total_params:,}",
            flush=True,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd)
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=max(lr_warmup, 1)
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(max_epochs - lr_warmup, 1), eta_min=1e-6
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[lr_warmup]
        )

        no_improve = 0
        for ep in range(1, max_epochs + 1):
            t0 = time.perf_counter()
            cur_lr = optimizer.param_groups[0]["lr"]
            tr_loss, tr_acc, tr_f1 = _run_epoch(
                model, loaders["train"], criterion, device, optimizer, scaler, grad_clip_norm=5.0
            )
            va_loss, va_acc, va_f1 = _run_epoch(model, loaders["validation"], criterion, device)
            scheduler.step()
            dt = time.perf_counter() - t0

            improved = (va_f1 > best_f1 + 1e-5) or (
                abs(va_f1 - best_f1) <= 1e-5 and va_loss < best_val_loss
            )
            if improved:
                best_f1, best_val_loss, best_epoch, no_improve = va_f1, va_loss, ep, 0
                torch.save(
                    {
                        "model_name": "densenet121",
                        "pretrained": False,
                        "epoch": ep,
                        "stage": "from_scratch",
                        "val_macro_f1": va_f1,
                        "val_loss": va_loss,
                        "state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            else:
                no_improve += 1

            history.append({
                "epoch": ep,
                "stage": "from_scratch",
                "lr": cur_lr,
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5),
                "train_macro_f1": round(tr_f1, 5),
                "val_loss": round(va_loss, 5),
                "val_acc": round(va_acc, 5),
                "val_macro_f1": round(va_f1, 5),
                "epoch_time_sec": round(dt, 2),
            })
            mark = " *" if improved else ""
            print(
                f"  [Scratch {ep:02d}/{max_epochs}] lr={cur_lr:.2e} "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f} ({dt:.1f}s){mark}",
                flush=True,
            )
            if no_improve >= patience:
                stopped_early = True
                print(f"[densenet121] Early stopping at epoch {ep} (best: {best_epoch}).", flush=True)
                break

        warmup_trainable = trainable_params
        finetune_trainable = trainable_params
        training_mode = "from_scratch"
    else:
        # 2-stage transfer learning
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        total_params, warmup_trainable = count_parameters(model)

        warmup_epochs = int(config.get("warmup_epochs", 5))
        finetune_epochs = int(config.get("finetune_epochs", 20))
        patience = int(config.get("early_stopping_patience", 7))
        wd = float(config.get("weight_decay", 1e-4))

        opt_w = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(config.get("warmup_lr", 1e-3)),
            weight_decay=wd,
        )
        global_ep = 0
        for ep in range(1, warmup_epochs + 1):
            global_ep += 1
            t0 = time.perf_counter()
            tr_loss, tr_acc, tr_f1 = _run_epoch(model, loaders["train"], criterion, device, opt_w, scaler)
            va_loss, va_acc, va_f1 = _run_epoch(model, loaders["validation"], criterion, device)
            dt = time.perf_counter() - t0
            improved = (va_f1 > best_f1 + 1e-5) or (
                abs(va_f1 - best_f1) <= 1e-5 and va_loss < best_val_loss
            )
            if improved:
                best_f1, best_val_loss, best_epoch = va_f1, va_loss, global_ep
                torch.save(
                    {
                        "model_name": "densenet121",
                        "pretrained": True,
                        "epoch": global_ep,
                        "stage": "warmup",
                        "val_macro_f1": va_f1,
                        "val_loss": va_loss,
                        "state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            history.append({
                "epoch": global_ep,
                "stage": "warmup",
                "lr": opt_w.param_groups[0]["lr"],
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5),
                "train_macro_f1": round(tr_f1, 5),
                "val_loss": round(va_loss, 5),
                "val_acc": round(va_acc, 5),
                "val_macro_f1": round(va_f1, 5),
                "epoch_time_sec": round(dt, 2),
            })
            print(
                f"  [Warmup {ep:02d}/{warmup_epochs}] tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f} ({dt:.1f}s)"
                + (" *" if improved else ""),
                flush=True,
            )

        for p in model.parameters():
            p.requires_grad = True
        _, finetune_trainable = count_parameters(model)
        opt_ft = torch.optim.AdamW(
            model.parameters(), lr=float(config.get("finetune_lr", 1e-4)), weight_decay=wd
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_ft, T_max=max(finetune_epochs, 1), eta_min=1e-6
        )
        no_improve = 0
        for ep in range(1, finetune_epochs + 1):
            global_ep += 1
            t0 = time.perf_counter()
            cur_lr = opt_ft.param_groups[0]["lr"]
            tr_loss, tr_acc, tr_f1 = _run_epoch(model, loaders["train"], criterion, device, opt_ft, scaler)
            va_loss, va_acc, va_f1 = _run_epoch(model, loaders["validation"], criterion, device)
            sched.step()
            dt = time.perf_counter() - t0
            improved = (va_f1 > best_f1 + 1e-5) or (
                abs(va_f1 - best_f1) <= 1e-5 and va_loss < best_val_loss
            )
            if improved:
                best_f1, best_val_loss, best_epoch, no_improve = va_f1, va_loss, global_ep, 0
                torch.save(
                    {
                        "model_name": "densenet121",
                        "pretrained": True,
                        "epoch": global_ep,
                        "stage": "finetune",
                        "val_macro_f1": va_f1,
                        "val_loss": va_loss,
                        "state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            else:
                no_improve += 1
            history.append({
                "epoch": global_ep,
                "stage": "finetune",
                "lr": cur_lr,
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5),
                "train_macro_f1": round(tr_f1, 5),
                "val_loss": round(va_loss, 5),
                "val_acc": round(va_acc, 5),
                "val_macro_f1": round(va_f1, 5),
                "epoch_time_sec": round(dt, 2),
            })
            print(
                f"  [FineTune {ep:02d}/{finetune_epochs}] lr={cur_lr:.2e} "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f} ({dt:.1f}s)"
                + (" *" if improved else ""),
                flush=True,
            )
            if no_improve >= patience:
                stopped_early = True
                print(f"[densenet121] Early stopping at epoch {global_ep} (best: {best_epoch}).", flush=True)
                break
        training_mode = "pretrained_two_stage"

    total_sec = time.perf_counter() - total_start
    train_summary = {
        "training_mode": training_mode,
        "total_params": total_params,
        "warmup_trainable_params": warmup_trainable,
        "finetune_trainable_params": finetune_trainable,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 5),
        "best_val_loss": round(best_val_loss, 5),
        "stopped_early": stopped_early,
        "total_train_time_sec": round(total_sec, 2),
    }

    with open(metrics_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return history, train_summary


# ---------------------------------------------------------------------------
# 4. Evaluation, Visualization & Reporting
# ---------------------------------------------------------------------------
def benchmark_latency(model: nn.Module, device: torch.device, input_size: int = 224) -> Tuple[float, float]:
    model.eval()
    model.to(device)
    dummy = torch.randn(1, 3, input_size, input_size, device=device)
    warmup = 15 if device.type == "cuda" else 5
    runs = 80 if device.type == "cuda" else 25
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    return round((elapsed / runs) * 1000.0, 3), round(runs / elapsed, 2)


def evaluate_densenet121(
    model: nn.Module,
    test_loader: DataLoader,
    test_dataset,
    class_names: List[str],
    output_dir: Path,
    device: torch.device,
    train_summary: dict,
    checkpoint_name: str,
    input_size: int = 224,
) -> Tuple[dict, np.ndarray, np.ndarray, List[dict]]:
    ckpt_path = output_dir / "checkpoints" / checkpoint_name
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    all_probs, all_targets = [], []
    with torch.no_grad():
        for images, targets in test_loader:
            logits = model(images.to(device, non_blocking=True))
            all_probs.append(F.softmax(logits, dim=1).cpu().numpy())
            all_targets.append(targets.numpy())

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = y_prob.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    roc_auc_macro = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    per_class_auc = {
        cls: round(float(roc_auc_score((y_true == idx).astype(int), y_prob[:, idx])), 5)
        for idx, cls in enumerate(class_names)
    }
    cls_report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    predictions, misclassified = [], []
    for i, (sample_path, true_idx) in enumerate(test_dataset.samples):
        pred_idx = int(y_pred[i])
        rec = {
            "index": i,
            "filename": os.path.basename(sample_path),
            "path": sample_path,
            "true_idx": int(true_idx),
            "pred_idx": pred_idx,
            "true_label": class_names[true_idx],
            "pred_label": class_names[pred_idx],
            "confidence": round(float(y_prob[i, pred_idx]), 4),
            "correct": bool(pred_idx == true_idx),
            "probs": {class_names[c]: round(float(y_prob[i, c]), 4) for c in range(len(class_names))},
        }
        predictions.append(rec)
        if not rec["correct"]:
            misclassified.append(rec)
    misclassified.sort(key=lambda x: x["confidence"], reverse=True)

    ckpt_size_mb = round(os.path.getsize(ckpt_path) / (1024 * 1024), 2)
    gpu_lat_ms, gpu_ips = (None, None)
    if device.type == "cuda":
        gpu_lat_ms, gpu_ips = benchmark_latency(model, device, input_size=input_size)
    cpu_lat_ms, cpu_ips = benchmark_latency(model, torch.device("cpu"), input_size=input_size)

    test_metrics = {
        "model_name": "densenet121",
        "num_test_samples": int(len(y_true)),
        "num_errors": int(len(misclassified)),
        "test_accuracy": round(acc, 5),
        "macro_precision": round(macro_prec, 5),
        "macro_recall": round(macro_rec, 5),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "roc_auc_ovr_macro": round(roc_auc_macro, 5),
        "per_class_roc_auc": per_class_auc,
        "classification_report": cls_report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "checkpoint_size_mb": ckpt_size_mb,
        "gpu_latency_ms": gpu_lat_ms,
        "gpu_throughput_ips": gpu_ips,
        "cpu_latency_ms": cpu_lat_ms,
        "cpu_throughput_ips": cpu_ips,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "train_summary": train_summary,
    }

    with open(metrics_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)
    with open(metrics_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    print(
        f"[densenet121] TEST | Acc={acc*100:.2f}% | Macro-F1={macro_f1*100:.2f}% | "
        f"AUC={roc_auc_macro:.4f} | Errors={len(misclassified)}/{len(y_true)} | "
        f"Size={ckpt_size_mb:.1f}MB | GPU={gpu_lat_ms}ms | CPU={cpu_lat_ms}ms",
        flush=True,
    )
    return test_metrics, y_true, y_prob, misclassified


def save_figures(
    history: List[dict],
    test_metrics: dict,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    misclassified: List[dict],
    class_names: List[str],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    best_epoch = test_metrics["train_summary"]["best_epoch"]

    # 1. Learning curves
    if history:
        epochs = [h["epoch"] for h in history]
        warmup_end = max([h["epoch"] for h in history if h["stage"] == "warmup"], default=0)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        for ax, tr_k, va_k, title, scale in [
            (axes[0], "train_loss", "val_loss", "DenseNet121 — Loss", 1.0),
            (axes[1], "train_acc", "val_acc", "DenseNet121 — Accuracy (%)", 100.0),
            (axes[2], "train_macro_f1", "val_macro_f1", "DenseNet121 — Macro-F1 (%)", 100.0),
        ]:
            ax.plot(epochs, [h[tr_k] * scale for h in history], "-o", ms=3.5, label="Train", color="#2E86AB")
            ax.plot(epochs, [h[va_k] * scale for h in history], "-s", ms=3.5, label="Val", color="#E63946")
            if warmup_end > 0:
                ax.axvline(warmup_end + 0.5, color="gray", ls="--", alpha=0.7, label="Unfreeze")
            ax.axvline(best_epoch, color="#2A9D8F", ls=":", lw=1.8, label=f"Best (Ep {best_epoch})")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        mode_str = "Transfer Learning 2 giai đoạn" if warmup_end > 0 else "Huấn luyện từ đầu (From Scratch)"
        plt.suptitle(f"DenseNet121 — {mode_str}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(fig_dir / "learning_curves.png", dpi=150)
        plt.close(fig)

    # 2. Confusion matrix
    cm = np.array(test_metrics["confusion_matrix"])
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[0], cbar=False)
    axes[0].set_title("DenseNet121 — Confusion Matrix (Số lượng)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    sns.heatmap(cm_norm * 100, annot=True, fmt=".1f", cmap="YlGnBu", xticklabels=class_names, yticklabels=class_names, ax=axes[1], cbar=False, vmin=0, vmax=100)
    axes[1].set_title("DenseNet121 — Confusion Matrix (%)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. ROC curves
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = ["#E63946", "#F4A261", "#2A9D8F"]
    for i, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_prob[:, i])
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2, label=f"{cls} (AUC = {auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest) — DenseNet121")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 4. Misclassified samples
    if not misclassified:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, "DenseNet121: 0 lỗi trên tập Test!", ha="center", va="center", fontsize=14, fontweight="bold", color="#2A9D8F")
        ax.axis("off")
        plt.savefig(fig_dir / "misclassified_samples.png", dpi=150)
        plt.close(fig)
    else:
        items = misclassified[:12]
        cols = min(4, len(items))
        rows = int(np.ceil(len(items) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.6))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, item in zip(np.atleast_1d(axes).ravel(), items):
            with Image.open(item["path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"True: {item['true_label']}\nPred: {item['pred_label']} ({item['confidence']*100:.1f}%)", fontsize=8.5, color="#C73E1D")
        plt.suptitle(f"Ảnh dự đoán sai — DenseNet121 (Tổng: {len(misclassified)})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(fig_dir / "misclassified_samples.png", dpi=150)
        plt.close(fig)


def write_report(config: dict, history: List[dict], test_metrics: dict, misclassified: List[dict], class_names: List[str], output_dir: Path) -> Path:
    pretrained = bool(config.get("pretrained", False))
    ts = test_metrics["train_summary"]
    cr = test_metrics["classification_report"]
    per_auc = test_metrics["per_class_roc_auc"]
    ckpt_name = config.get("checkpoint_name", "best_model.pt" if pretrained else "best_model_from_scratch.pt")

    per_class_md = "\n".join(
        f"| `{cls}` | {cr[cls]['precision']*100:.2f}% | {cr[cls]['recall']*100:.2f}% | "
        f"{cr[cls]['f1-score']*100:.2f}% | {per_auc[cls]:.4f} | {int(cr[cls]['support'])} |"
        for cls in class_names
    )
    if not misclassified:
        err_md = "> Đạt 100% độ chính xác (0 lỗi) trên tập Test."
    else:
        rows = [
            "| STT | Tên file | Nhãn thật | Dự đoán | Độ tin cậy |",
            "| :---: | :--- | :--- | :--- | :---: |",
        ]
        for idx, it in enumerate(misclassified, 1):
            rows.append(f"| {idx} | `{it['filename']}` | `{it['true_label']}` | `{it['pred_label']}` | {it['confidence']*100:.1f}% |")
        err_md = "\n".join(rows)

    mode_title = "Pretrained (Transfer Learning)" if pretrained else "From Scratch (weights=None)"
    md = f"""# Báo Cáo Phân Tích Mô Hình: DenseNet121 ({mode_title})

## 1. Cấu Hình & Thông Số
- **Kiến trúc**: `torchvision.models.densenet121` (`pretrained = {pretrained}`)
- **Tổng số tham số**: `{ts['total_params']:,}` ({ts['total_params']/1e6:.2f}M)
- **Checkpoint (`{ckpt_name}`)**: **{test_metrics['checkpoint_size_mb']:.2f} MB**
- **Phần cứng**: `{test_metrics['gpu_name']}` | **Seed**: `{config.get('seed', 42)}` | **Batch Size**: `{config.get('batch_size', 32)}`

## 2. Quá Trình Huấn Luyện
- **Epochs đã chạy**: `{ts['epochs_completed']}` | **Best Epoch**: `{ts['best_epoch']}` (`val_macro_f1 = {ts['best_val_macro_f1']*100:.2f}%`, `val_loss = {ts['best_val_loss']:.4f}`)
- **Thời gian huấn luyện**: **{ts['total_train_time_sec']:.1f}s** (~{ts['total_train_time_sec']/60:.2f} phút)

![Learning Curves](figures/learning_curves.png)

## 3. Kết Quả Trên Tập Test ({test_metrics['num_test_samples']} ảnh)

| Chỉ số | Giá trị |
| :--- | :---: |
| **Test Accuracy** | **{test_metrics['test_accuracy']*100:.2f}%** ({test_metrics['num_test_samples'] - test_metrics['num_errors']}/{test_metrics['num_test_samples']}) |
| **Macro Precision / Recall / F1** | {test_metrics['macro_precision']*100:.2f}% / {test_metrics['macro_recall']*100:.2f}% / **{test_metrics['macro_f1']*100:.2f}%** |
| **ROC-AUC (OvR Macro)** | **{test_metrics['roc_auc_ovr_macro']:.4f}** |
| **GPU / CPU Latency (batch=1)** | {test_metrics['gpu_latency_ms']} ms / {test_metrics['cpu_latency_ms']} ms |

### Chi tiết từng lớp
| Lớp | Precision | Recall | F1-Score | ROC-AUC | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
{per_class_md}

![Confusion Matrix](figures/confusion_matrix.png)
![ROC Curves](figures/roc_curves.png)

## 4. Phân Tích Lỗi Sai ({test_metrics['num_errors']}/{test_metrics['num_test_samples']})
{err_md}

![Misclassified Samples](figures/misclassified_samples.png)
"""
    report_path = output_dir / "REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[densenet121] Report saved -> {report_path}", flush=True)
    return report_path


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone DenseNet121 trainer/evaluator for iBean.")
    parser.add_argument("--config", type=str, default=str(MODEL_DIR / "config.json"), help="Path to config.json")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory for iBean dataset")
    parser.add_argument("--output-dir", type=str, default=str(MODEL_DIR), help="Directory to save outputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights (2-stage)")
    mode.add_argument("--from-scratch", action="store_true", help="Train from scratch (weights=None)")
    parser.add_argument("--epochs", type=int, default=None, help="Max epochs (from-scratch) or finetune epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    if args.data_dir is not None:
        config["data_dir"] = args.data_dir
    if args.pretrained:
        config["pretrained"] = True
        config["checkpoint_name"] = "best_model.pt"
    elif args.from_scratch:
        config["pretrained"] = False
        config["checkpoint_name"] = "best_model_from_scratch.pt"
    if args.epochs is not None:
        if config.get("pretrained", False):
            config["finetune_epochs"] = args.epochs
        else:
            config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.lr is not None:
        config["lr"] = args.lr
    if args.seed is not None:
        config["seed"] = args.seed

    output_dir = Path(args.output_dir)
    pretrained = bool(config.get("pretrained", False))
    checkpoint_name = config.get(
        "checkpoint_name", "best_model.pt" if pretrained else "best_model_from_scratch.pt"
    )

    seed_everything(int(config.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"STANDALONE DenseNet121 | pretrained={pretrained} | device={device}")
    print("=" * 72, flush=True)

    loaders, ds_dict, class_names = get_dataloaders(
        data_dir=config.get("data_dir", "/content/ibean_data"),
        batch_size=int(config.get("batch_size", 32)),
        num_workers=int(config.get("num_workers", 2)),
        input_size=int(config.get("input_size", 224)),
        seed=int(config.get("seed", 42)),
    )

    model = build_densenet121(num_classes=len(class_names), pretrained=pretrained).to(device)

    if args.eval_only:
        hist_path = output_dir / "metrics" / "history.json"
        history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
        prev_metrics_path = output_dir / "metrics" / "test_metrics.json"
        if prev_metrics_path.exists():
            train_summary = json.loads(prev_metrics_path.read_text(encoding="utf-8")).get("train_summary", {})
        else:
            total_p, train_p = count_parameters(model)
            train_summary = {
                "training_mode": "pretrained_two_stage" if pretrained else "from_scratch",
                "total_params": total_p,
                "warmup_trainable_params": train_p,
                "finetune_trainable_params": train_p,
                "epochs_completed": len(history),
                "best_epoch": 0,
                "best_val_macro_f1": 0.0,
                "best_val_loss": 0.0,
                "stopped_early": False,
                "total_train_time_sec": 0.0,
            }
    else:
        history, train_summary = train_densenet121(model, loaders, config, output_dir, device)

    test_metrics, y_true, y_prob, misclassified = evaluate_densenet121(
        model=model,
        test_loader=loaders["test"],
        test_dataset=ds_dict["test"],
        class_names=class_names,
        output_dir=output_dir,
        device=device,
        train_summary=train_summary,
        checkpoint_name=checkpoint_name,
        input_size=int(config.get("input_size", 224)),
    )
    save_figures(history, test_metrics, y_true, y_prob, misclassified, class_names, output_dir / "figures")
    write_report(config, history, test_metrics, misclassified, class_names, output_dir)
    print("DONE!", flush=True)


if __name__ == "__main__":
    main()
