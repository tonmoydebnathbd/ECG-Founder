import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.modules.setdefault("torch", types.SimpleNamespace(Tensor=object, load=lambda *args, **kwargs: {}))
sys.modules.setdefault(
    "state",
    types.SimpleNamespace(read_shared_state=lambda: {}, write_param_stats=lambda stats: None),
)
import param_observer


class FakeCheckpoint:
    def __init__(self, name: str = "best_macro_f1.pth", mtime: float = 1.0):
        self.name = name
        self.mtime = mtime

    def stat(self):
        return types.SimpleNamespace(st_mtime=self.mtime)

    def __eq__(self, other):
        return isinstance(other, FakeCheckpoint) and self.name == other.name


def test_observer_uses_current_epoch_and_writes_frontend_param_stats(monkeypatch):
    checkpoint = FakeCheckpoint()

    written_stats = []
    history_entries = []

    monkeypatch.setattr(param_observer, "find_best_checkpoint", lambda round_name: checkpoint)
    monkeypatch.setattr(
        param_observer,
        "compute_param_stats",
        lambda ckpt: {
            "layers": [],
            "global_norm": 0.0,
            "trainable_params": 12,
            "frozen_params": 4,
        },
    )
    monkeypatch.setattr(param_observer, "write_param_stats", written_stats.append)
    monkeypatch.setattr(
        param_observer,
        "append_to_param_history",
        lambda round_name, epoch, stats: history_entries.append((round_name, epoch, stats)),
    )

    tracker = param_observer.ObserverTracker()
    processed = param_observer.process_training_state(
        {
            "status": "training",
            "round": "round_7",
            "current_epoch": 3,
            "updated_at": "2026-05-25T20:00:00",
        },
        tracker,
    )

    assert processed is True
    assert written_stats == [
        {
            "round": "round_7",
            "epoch": 3,
            "timestamp": "2026-05-25T20:00:00",
            "layers": [],
            "global_norm": 0.0,
            "trainable_params": 12,
            "frozen_params": 4,
        }
    ]
    assert history_entries[0][0] == "round_7"
    assert history_entries[0][1] == 3


def test_observer_resamples_when_checkpoint_mtime_changes_without_new_epoch(monkeypatch):
    checkpoint = FakeCheckpoint()

    writes = []
    monkeypatch.setattr(param_observer, "find_best_checkpoint", lambda round_name: checkpoint)
    monkeypatch.setattr(
        param_observer,
        "compute_param_stats",
        lambda ckpt: {
            "layers": [],
            "global_norm": 0.0,
            "trainable_params": 12,
            "frozen_params": 4,
        },
    )
    monkeypatch.setattr(param_observer, "write_param_stats", lambda stats: writes.append(stats))
    monkeypatch.setattr(param_observer, "append_to_param_history", lambda round_name, epoch, stats: None)

    tracker = param_observer.ObserverTracker()
    state = {"status": "training", "round": "round_7", "current_epoch": 3}

    assert param_observer.process_training_state(state, tracker) is True
    assert param_observer.process_training_state(state, tracker) is False

    checkpoint.mtime += 2
    assert param_observer.process_training_state(state, tracker) is True
    assert len(writes) == 2


def test_observer_resets_tracking_only_after_idle():
    tracker = param_observer.ObserverTracker(
        last_epoch=3,
        current_round="round_7",
        last_ckpt_path=Path("best_macro_f1.pth"),
        last_ckpt_mtime=1.0,
    )

    param_observer.reset_tracker_for_status({"status": "done"}, tracker)
    assert tracker.current_round == "round_7"
    assert tracker.last_epoch == 3

    param_observer.reset_tracker_for_status({"status": "idle"}, tracker)
    assert tracker.current_round is None
    assert tracker.last_epoch is None
    assert tracker.last_ckpt_path is None
    assert tracker.last_ckpt_mtime is None
