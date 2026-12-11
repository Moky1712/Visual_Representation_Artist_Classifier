import json
import random
from pathlib import Path

import numpy as np
import torch

from .model import build_model


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())


def load_run(run_dir, device=None, checkpoint="best.pt"):
    """Load a trained model plus its class names and config from a run folder."""
    run_dir = Path(run_dir)
    device = device or get_device()
    config = load_json(run_dir / "config.json")
    classes = load_json(run_dir / "classes.json")
    model = build_model(len(classes), **config.get("model_kwargs", {}))
    state = torch.load(run_dir / checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), classes, config
