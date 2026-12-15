import csv
import os

import torch
from torch import nn

from dataloader import get_dataloaders
from model import RecipeTransformer
from train import run_epoch

RUNS = ["baseline", "warmup_500", "heads_8"]

PWD = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.join(PWD, "experiments")
MODEL_ARGS = ["d_model", "num_heads", "num_encoder_layers", "num_decoder_layers",
              "dim_feedforward", "max_src_length", "max_tgt_length"]


def load_config(run):
    with open(os.path.join(EXPERIMENTS_DIR, run, "config.csv")) as f:
        return next(csv.DictReader(f))


def load_model(run, device):
    config = load_config(run)
    model = RecipeTransformer(
        int(config["src_vocab_size"]), int(config["tgt_vocab_size"]),
        int(config["src_pad_idx"]), int(config["tgt_pad_idx"]),
        dropout=float(config["dropout"]), initialization=config["initialization"],
        **{k: int(config[k]) for k in MODEL_ARGS})
    checkpoint = torch.load(os.path.join(EXPERIMENTS_DIR, run, "best.pt"),
                            map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device), config, checkpoint["epoch"]


def main():
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    loaders, ing_tok, step_tok = get_dataloaders()
    rows = []
    for run in RUNS:
        model, config, epoch = load_model(run, device)
        assert int(config["src_vocab_size"]) == len(ing_tok)
        assert int(config["tgt_vocab_size"]) == len(step_tok)
        criterion = nn.CrossEntropyLoss(ignore_index=model.tgt_pad_idx,
                                        label_smoothing=float(config["label_smoothing"]))
        row = {"run": run, "best_epoch": epoch}
        for split in ["val", "test"]:
            loss, ppl = run_epoch(model, loaders[split], criterion, device)
            row[f"{split}_loss"] = loss
            row[f"{split}_perplexity"] = ppl
        print(row, flush=True)
        rows.append(row)

    with open(os.path.join(EXPERIMENTS_DIR, "test_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
