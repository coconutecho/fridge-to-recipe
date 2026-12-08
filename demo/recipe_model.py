"""Generate a recipe with the trained Transformer."""
import csv
import sys
from functools import lru_cache
from pathlib import Path

import torch

RECIPE_DIR = Path(__file__).resolve().parent.parent / "recipe"
RUN_DIR = RECIPE_DIR / "experiments" / "warmup_500"
sys.path.insert(0, str(RECIPE_DIR))


def available():
    """Check that the real checkpoint is present, not a Git LFS pointer."""
    checkpoint = RUN_DIR / "best.pt"
    return checkpoint.exists() and checkpoint.stat().st_size > 1_000_000


@lru_cache(maxsize=1)
def load():
    """Load the tokenizers and model."""
    from dataloader import get_dataloaders
    from model import RecipeTransformer

    _, ing_tok, step_tok = get_dataloaders()
    with open(RUN_DIR / "config.csv") as f:
        cfg = next(csv.DictReader(f))
    sizes = ["d_model", "num_heads", "num_encoder_layers", "num_decoder_layers", "dim_feedforward",
             "src_vocab_size", "tgt_vocab_size", "src_pad_idx", "tgt_pad_idx", "max_src_length", "max_tgt_length"]
    model = RecipeTransformer(**{k: int(cfg[k]) for k in sizes})
    if (len(ing_tok), len(step_tok)) != (int(cfg["src_vocab_size"]), int(cfg["tgt_vocab_size"])):
        raise ValueError("Recipe vocabulary does not match the checkpoint")
    model.load_state_dict(torch.load(RUN_DIR / "best.pt", map_location="cpu")["model_state_dict"])
    return model.eval(), ing_tok, step_tok


def generate(ingredients):
    """Return numbered cooking steps for a list of ingredients."""
    from train import greedy_decode

    model, ing_tok, step_tok = load()
    known = [i for i in ingredients if i in ing_tok.stoi]
    if not known:
        return "None of these ingredients are in the recipe vocabulary."
    ids = greedy_decode(model, torch.tensor([ing_tok.encode(known)]),
                        step_tok.stoi["<bos>"], step_tok.stoi["<eos>"])[0].tolist()
    words = [step_tok.itos[i] for i in ids]
    text = " ".join(w for w in words if w not in ("<bos>", "<eos>", "<pad>", "<unk>"))
    steps = [s.strip() for s in text.split("<sep>") if s.strip()]
    return "\n".join(f"{n}. {s}" for n, s in enumerate(steps, 1))
