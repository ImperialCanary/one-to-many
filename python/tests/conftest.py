import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

# Tests run on CPU by default so they are deterministic and do not need a GPU.
os.environ.setdefault("CWAR_DEVICE", "cpu")


def models_available() -> bool:
    from cwar.util import models_dir

    return (models_dir() / "dinov2-small" / "model.safetensors").exists()


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture(scope="session")
def tiny_data(tmp_path_factory):
    """A tiny end-to-end dataset: a cabinet reference (lifted, authored) and one target with live frames,
    exported into a server data root. Built once per test session on the CPU."""
    from cwar.lifting.lift import LiftConfig
    from cwar.pipeline import author_guidance, export_web, lift_instance
    from cwar.synth.dataset import generate_instance
    from cwar.util import dump_json

    root = tmp_path_factory.mktemp("tiny")
    synth = root / "synth"
    ref = generate_instance("cabinet", "ref", synth, seed=0, reference=True, n_train=16, n_test=3, n_live=0,
                            res=(160, 120), detail=0.5, device="cpu")
    tgt = generate_instance("cabinet", "t1", synth, seed=11, reference=False, n_train=0, n_test=0, n_live=4,
                            res=(160, 120), detail=0.5, device="cpu")
    pm = lift_instance(ref, masks="gt", features="handcrafted", device="cpu",
                       cfg=LiftConfig(min_part_gaussians=8, min_view_pixels=4))
    data = root / "data"
    pkg = author_guidance(ref, pm)
    dump_json(pkg, data / "guidance" / f"{pkg['id']}.json")
    export_web(ref, data / "instances" / "cabinet" / "ref", pm)
    export_web(tgt, data / "instances" / "cabinet" / "t1", use_gt_parts=True)
    yield {"root": root, "synth": synth, "data": data, "ref": ref, "target": tgt, "partmap": pm, "guidance": pkg}
    shutil.rmtree(root, ignore_errors=True)
