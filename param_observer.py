"""
param_observer.py
独立参数统计观察者进程，监控训练进度并计算各层权重统计信息。
"""
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import sys
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "VS vibe coding files/ecg-annotation-platform/proxy-server"))
from state import read_shared_state, write_param_stats

ECGFOUNDER_BASE = Path("D:/ECG founder/ECGFounder")
OUTPUTS_DIR = ECGFOUNDER_BASE / "outputs"
SHARED_STATE_FILE = ECGFOUNDER_BASE / "shared_state.json"
PARAM_STATS_FILE = ECGFOUNDER_BASE / "param_stats.json"


@dataclass
class ObserverTracker:
    last_epoch: Optional[int] = None
    current_round: Optional[str] = None
    last_ckpt_path: Optional[Path] = None
    last_ckpt_mtime: Optional[float] = None


def find_best_checkpoint(round_name: str) -> Optional[Path]:
    """Return the latest best_*.pth checkpoint for the given round."""
    round_dir = OUTPUTS_DIR / round_name
    if not round_dir.exists():
        return None
    # Match any best_*.pth - supports MIT-BIH and CPSC2018 naming
    candidates = list(round_dir.glob("best_*.pth"))
    if not candidates:
        return None
    # Return the most recently modified
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _state_epoch(state: dict) -> Optional[int]:
    epoch = state.get("current_epoch", state.get("epoch"))
    if epoch is None:
        return None
    return int(epoch)


def _with_live_metadata(stats: dict, state: dict, round_name: str, epoch: int) -> dict:
    enriched = dict(stats)
    enriched.setdefault("round", round_name)
    enriched.setdefault("epoch", epoch)
    enriched.setdefault("timestamp", state.get("updated_at") or datetime.now().isoformat())
    return enriched


def compute_param_stats(checkpoint_path: Path) -> dict:
    """Load .pth checkpoint and compute per-layer statistics."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    # Extract state_dict from checkpoint (handle different formats)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif "model" in ckpt and isinstance(ckpt["model"], dict):
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    layers = []
    total_norm = 0.0
    trainable = 0
    frozen = 0

    for name, param in state_dict.items():
        if not isinstance(param, torch.Tensor):
            continue
        # 跳过 0 维标量（如 BatchNorm 的 num_batches_tracked）
        if param.dim() == 0:
            continue
        data = param.detach().cpu().float()
        grad = param.grad
        grad_data = grad.detach().cpu().float() if grad is not None else None

        item = {
            "name": name,
            "shape": list(data.shape),
            "mean": float(data.mean().item()),
            "std": float(data.std().item()) if data.numel() > 1 else 0.0,
            "min": float(data.min().item()),
            "max": float(data.max().item()),
            "grad_mean": float(grad_data.mean().item()) if grad_data is not None else None,
            "grad_std": float(grad_data.std().item()) if grad_data is not None and grad_data.numel() > 1 else None,
        }
        layers.append(item)

        # global gradient norm for training stability monitoring
        if grad_data is not None:
            total_norm += (grad_data.norm().item() ** 2)

        if param.requires_grad:
            trainable += param.numel()
        else:
            frozen += param.numel()

    global_norm = total_norm ** 0.5

    return {
        "layers": layers,
        "global_norm": global_norm,
        "trainable_params": trainable,
        "frozen_params": frozen,
    }


def append_to_param_history(round_name: str, epoch: int, stats: dict) -> None:
    """Append epoch stats to outputs/round_name/param_history.json."""
    hist_file = OUTPUTS_DIR / round_name / "param_history.json"

    if hist_file.exists():
        history = json.loads(hist_file.read_text(encoding="utf-8"))
    else:
        history = {"round": round_name, "epochs": []}

    # Skip if this epoch already exists
    existing_epochs = [e["epoch"] for e in history["epochs"]]
    if epoch in existing_epochs:
        return

    history["epochs"].append({
        "epoch": epoch,
        "timestamp": datetime.now().isoformat(),
        "global_norm": stats["global_norm"],
        "trainable_params": stats["trainable_params"],
        "frozen_params": stats["frozen_params"],
        "layer_summary": [
            {"name": l["name"], "mean": l["mean"], "std": l["std"]}
            for l in stats["layers"]
        ],
    })

    hist_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")


def reset_tracker_for_status(state: dict, tracker: ObserverTracker) -> None:
    if state.get("status", "idle") != "idle":
        return
    tracker.last_epoch = None
    tracker.current_round = None
    tracker.last_ckpt_path = None
    tracker.last_ckpt_mtime = None


def process_training_state(state: dict, tracker: ObserverTracker) -> bool:
    if state.get("status", "idle") != "training":
        reset_tracker_for_status(state, tracker)
        return False

    round_name = state.get("round")
    epoch = _state_epoch(state)
    if not round_name or epoch is None:
        return False

    new_round = round_name != tracker.current_round
    new_epoch = epoch != tracker.last_epoch

    ckpt = find_best_checkpoint(round_name)
    if ckpt is None:
        if new_round:
            tracker.current_round = round_name
            tracker.last_epoch = None
            tracker.last_ckpt_path = None
            tracker.last_ckpt_mtime = None
        return False

    current_mtime = ckpt.stat().st_mtime
    ckpt_changed = ckpt != tracker.last_ckpt_path or current_mtime != tracker.last_ckpt_mtime
    if not (new_round or new_epoch or ckpt_changed):
        return False

    stats = _with_live_metadata(compute_param_stats(ckpt), state, round_name, epoch)
    write_param_stats(stats)
    append_to_param_history(round_name, epoch, stats)

    tracker.current_round = round_name
    tracker.last_epoch = epoch
    tracker.last_ckpt_path = ckpt
    tracker.last_ckpt_mtime = current_mtime

    print(f"[param_observer] round={round_name} epoch={epoch} "
          f"layers={len(stats['layers'])} global_norm={stats['global_norm']:.4f}")
    return True


def main(poll_interval: float = 5.0, idle_interval: float = 30.0) -> None:
    """Main polling loop. Active training: 5s poll, idle/done: 30s poll."""
    tracker = ObserverTracker()

    print("[param_observer] 启动，开始监控训练状态...")

    while True:
        state = read_shared_state()
        status = state.get("status", "idle")

        # Reset tracking when training is done/error/idle
        if status in ("done", "error", "idle"):
            reset_tracker_for_status(state, tracker)
            time.sleep(idle_interval)
            continue

        # Only process when status is "training"
        if status == "training":
            process_training_state(state, tracker)

        time.sleep(poll_interval)


if __name__ == "__main__":
    main()
