"""Re-evaluate trained runs without retraining.

Usage: python evaluate.py RUN_DIR [RUN_DIR ...] [--split val|test]

Each RUN_DIR must contain result.json and model.pt; the evaluation is
written to RUN_DIR/evaluation_<split>.json.
"""
import warnings

warnings.filterwarnings(
    "ignore", message=r".*torch\.jit\.script.*", category=FutureWarning
)

import argparse
import json
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from run import commit, training_data
from src.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    torch.set_num_threads(1)

    for run in args.runs:
        cfg = OmegaConf.create(json.loads((run / "result.json").read_text())["config"])
        model = instantiate(cfg.model)
        model.load_state_dict(torch.load(run / "model.pt"))
        result = {
            "commit": commit(),
            "evaluation": evaluate(model, training_data(cfg), cfg, args.split),
        }
        out = run / f"evaluation_{args.split}.json"
        out.write_text(json.dumps(result, indent=2))
        print(out)


if __name__ == "__main__":
    main()
