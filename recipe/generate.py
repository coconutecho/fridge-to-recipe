import torch

from dataloader import get_dataloaders
from evaluate import load_model
from tokenizer import BOS, EOS, PAD, SEP
from train import beam_search, greedy_decode

run = "warmup_500"

device = (
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


def deduplicate(steps):
    cleaned = []

    for step in steps:
        words = step.replace(",", " , ").split()
        unique_words = []

        for word in words:
            if unique_words and word == unique_words[-1]:
                continue

            if len(unique_words) > 1 and unique_words[-1] == "," and word == unique_words[-2]:
                unique_words.pop()
            else:
                unique_words.append(word)

        step = " ".join(unique_words).replace(" ,", ",")

        if not cleaned or step != cleaned[-1]:
            cleaned.append(step)

    return cleaned


def generate(ingredients, beam_size=5, dedup=True):
    _, ing_tok, step_tok = get_dataloaders()
    model, _, _ = load_model(run, device)
    model.eval()

    src = torch.tensor([ing_tok.encode(ingredients)]).to(device)

    bos = step_tok.stoi[BOS]
    eos = step_tok.stoi[EOS]

    if beam_size == 1:
        ids = greedy_decode(model, src, bos, eos)[0].tolist()
    else:
        ids = beam_search(
            model, src, bos, eos, beam_size=beam_size
        )[0].tolist()

    words = [step_tok.itos[i] for i in ids]

    if EOS in words:
        words = words[:words.index(EOS)]

    text = " ".join(w for w in words if w not in (BOS, PAD))
    steps = [s.strip() for s in text.split(SEP) if s.strip()]

    if dedup:
        steps = deduplicate(steps)

    return "\n".join(f"{n}. {s}" for n, s in enumerate(steps, 1))
