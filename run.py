import warnings

warnings.filterwarnings(
    "ignore", message=r".*torch\.jit\.script.*", category=FutureWarning
)

import json
import subprocess
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch

from src.data import tf_data
from src.evaluation import evaluate
from src.train import train


def commit():
    """Current git commit; marked as dirty if there are uncommitted changes."""
    repo = Path(__file__).resolve().parent
    git = lambda *a: subprocess.run(
        ["git", *a], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    sha = git("rev-parse", "HEAD")
    return sha + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def training_data(cfg):
    graphs = instantiate(cfg.data)
    if not isinstance(graphs, list):
        graphs = [graphs]
    return Batch.from_data_list(tf_data(graphs, cfg.data.beta))


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)

    data = training_data(cfg)
    model = instantiate(cfg.model)

    out = Path(HydraConfig.get().runtime.output_dir)
    history = train(model, data, ckpt_dir=out, **cfg.train)

    torch.save(model.state_dict(), out / "model.pt")
    result = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "commit": commit(),
        "final": history[-1],
        "evaluation": evaluate(model, data, cfg),
        "history": history,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
