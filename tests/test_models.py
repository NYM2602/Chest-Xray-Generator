"""Run from the project directory with python tests/test_models.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import torch
from utils.model_loader import FILES, locate, read_checkpoint, build, generate
from views.explainability import explain


def check(name, model, fast):
    if name == "Diffusion" and fast:
        model.steps = 2  # smoke test only
    x, _ = generate(name, model, 2, 1, 42)
    pics, titles = explain(name, model, x[0], 2, 42, 2080, 1)
    assert len(pics) == len(titles) > 0
    assert all(pic.width >= 64 for pic in pics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trust-pickle", action="store_true")
    parser.add_argument("--full", action="store_true", help="Use the complete diffusion schedule")
    args = parser.parse_args()
    torch.set_num_threads(2)
    failures = 0
    for name in FILES:
        path = locate(name)
        if path is None:
            print(name, "MISSING")
            failures += 1
            continue
        try:
            check(name, build(name, read_checkpoint(path, args.trust_pickle)), not args.full)
            print(name, "PASS")
        except Exception as exc:
            print(name, "FAIL", exc)
            failures += 1
    sys.exit(int(failures > 0))
