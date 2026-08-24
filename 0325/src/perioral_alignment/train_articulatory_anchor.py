from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .articulatory_projection import ArticulatoryAnchorNet


class AnchorDataset(Dataset):
    def __init__(self, manifest: str | Path) -> None:
        self.rows = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        geometry = np.load(row["geometry81"]).astype(np.float32)
        metadata = Path(row["projection63"]).parent
        anchors = np.load(metadata / "mouth_expression_delta3.npy", mmap_mode="r")
        target = np.asarray(anchors[int(row["frame_idx"])], dtype=np.float32).copy()
        return {"geometry": torch.from_numpy(geometry), "target": torch.from_numpy(target)}


def run_epoch(model, loader, optimizer, device, training: bool) -> dict[str, float]:
    model.train(training)
    totals = {"loss": 0.0, "mae_x": 0.0, "mae_y": 0.0, "mae_z": 0.0}
    count = 0
    for batch in tqdm(loader, desc="anchor_train" if training else "anchor_val", leave=False):
        geometry = batch["geometry"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            prediction = model(geometry)
            error = F.smooth_l1_loss(prediction, target, reduction="none")
            loss = (error * prediction.new_tensor([1.0, 2.5, 0.5])).mean()
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        absolute = (prediction.detach() - target).abs().mean(dim=0)
        batch_size = len(geometry)
        totals["loss"] += float(loss.detach()) * batch_size
        for axis, name in enumerate(("mae_x", "mae_y", "mae_z")):
            totals[name] += float(absolute[axis]) * batch_size
        count += batch_size
    return {name: value / max(count, 1) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train geometry-to-articulation mouth anchor")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--hidden-channels", type=int, default=256)
    parser.add_argument("--max-anchor-delta", type=float, default=0.18)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(AnchorDataset(args.train_manifest), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(AnchorDataset(args.val_manifest), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    model = ArticulatoryAnchorNet(args.hidden_channels, args.max_anchor_delta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    config = vars(args).copy()
    config["out_dir"] = str(config["out_dir"])
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, True)
        with torch.inference_mode():
            val_metrics = run_epoch(model, val_loader, None, device, False)
        payload = {"stage": model.architecture_version, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config, "train_metrics": train_metrics, "val_metrics": val_metrics}
        torch.save(payload, args.out_dir / "checkpoint_last.pth")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            torch.save(payload, args.out_dir / "checkpoint_best.pth")
        print(f"epoch={epoch:03d} train={train_metrics['loss']:.7f} val={val_metrics['loss']:.7f} val_mae_y={val_metrics['mae_y']:.6f}", flush=True)


if __name__ == "__main__":
    main()
