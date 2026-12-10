import os
import random

import torch

from dataloader import get_dataloaders
from evaluate import EXPERIMENTS_DIR, load_model
from tokenizer import BOS, EOS, PAD, SEP
from train import beam_search, greedy_decode

RUN = "warmup_500"
N_SAMPLES = 8
SEED = 0
BEAM_SIZE = 5


def to_text(ids, step_tok):
    words = [step_tok.itos[i] for i in ids]
    if EOS in words:
        words = words[:words.index(EOS)]
    text = " ".join(w for w in words if w not in (BOS, PAD))
    steps = [s.strip() for s in text.split(SEP) if s.strip()]
    return "\n".join(f"  {n}. {s}" for n, s in enumerate(steps, 1))



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    loaders, ing_tok, step_tok = get_dataloaders()
    model, _, _ = load_model(RUN, device)
    test = loaders["test"].dataset
    bos, eos = step_tok.stoi[BOS], step_tok.stoi[EOS]

    lines = []
    for i in random.Random(SEED).sample(range(len(test)), N_SAMPLES):
        ingredients, steps = test.recipes[i]
        src = torch.tensor([ing_tok.encode(ingredients)])
        greedy = greedy_decode(model, src, bos, eos)[0].tolist()
        beam = beam_search(model, src, bos, eos, beam_size=BEAM_SIZE)[0].tolist()
        lines += [f"=== test #{i}",
                    "Ingredients: " + ", ".join(sorted(ingredients)),
                    "Greedy:", to_text(greedy, step_tok),
                    f"Beam {BEAM_SIZE}:", to_text(beam, step_tok),
                    "Real recipe:", to_text(step_tok.encode(steps), step_tok),
                    ""]

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(EXPERIMENTS_DIR, RUN, "samples.txt"), "w") as f:
        f.write(text + "\n")
