"""Small shared helpers: device selection, JSON with numpy support, RNG, paths."""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

log = logging.getLogger("cwar")

REPO_ROOT = Path(__file__).resolve().parents[2]


def setup_logging(level: int | str = logging.INFO) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                            datefmt="%H:%M:%S")
    log.setLevel(level)


def get_device(prefer: str | None = None) -> str:
    """Return the torch device string. `CWAR_DEVICE` overrides auto-detection."""
    if prefer:
        return prefer
    env = os.environ.get("CWAR_DEVICE")
    if env:
        return env
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def models_dir() -> Path:
    """Where local model weights live (`CWAR_MODELS_DIR`, default `<repo>/models`)."""
    return Path(os.environ.get("CWAR_MODELS_DIR", REPO_ROOT / "models"))


def resolve_model(name_or_path: str) -> str:
    """Map a Hugging Face repo id to a local copy under models_dir() when one exists."""
    p = Path(name_or_path)
    if p.exists():
        return str(p)
    local = models_dir() / name_or_path.split("/")[-1]
    if local.exists():
        return str(local)
    return name_or_path


class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:  # noqa: D401
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return o.as_posix()
        if hasattr(o, "to_dict"):
            return o.to_dict()
        return super().default(o)


def dump_json(obj: Any, path: str | Path, indent: int | None = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, cls=NumpyJSONEncoder, indent=indent)
    os.replace(tmp, path)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def to_jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, cls=NumpyJSONEncoder))


def rng_from(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def timed(label: str) -> Iterator[None]:
    t0 = time.perf_counter()
    yield
    log.info("%s: %.2fs", label, time.perf_counter() - t0)


def normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)
