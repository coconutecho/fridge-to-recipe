import csv
import gzip
import json
import random
import sys
import os

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from tokenizer import IngredientTokenizer, StepTokenizer

PWD = os.path.dirname(os.path.abspath(__file__)) 
sys.path.append(str(PWD))

DATA_DIR = os.path.join(PWD, "data", "processed") 
SEED = 42


def load_recipes():
    with gzip.open(os.path.join(DATA_DIR, "recipes_clean.csv.gz"), "rt", newline="", encoding="utf-8") as f:
        return [(json.loads(r["yolo_ingredients"]), json.loads(r["steps"])) for r in csv.DictReader(f)]


class RecipeDataset(Dataset):
    def __init__(self, recipes, ing_tok, step_tok):
        self.recipes = recipes
        self.ing_tok = ing_tok
        self.step_tok = step_tok

    def __len__(self):
        return len(self.recipes)

    def __getitem__(self, i):
        ingredients, steps = self.recipes[i]
        return (torch.tensor(self.ing_tok.encode(ingredients)),
                torch.tensor(self.step_tok.encode(steps)))

    def collate(self, batch):
        src, tgt = zip(*batch)
        src = pad_sequence(src, batch_first=True, padding_value=self.ing_tok.pad_id)
        tgt = pad_sequence(tgt, batch_first=True, padding_value=self.step_tok.pad_id)
        return src, src == self.ing_tok.pad_id, tgt, tgt == self.step_tok.pad_id


def get_dataloaders(batch_size=64, sample=None, splits=[.8,.1,.1]):
    assert len(splits) == 3,  "need to have 3 values in split"
    splits = splits/np.sum(splits)

    recipes = load_recipes()
    random.Random(SEED).shuffle(recipes)
    n = len(recipes)
    splits_dict = {
        "train": recipes[:int(splits[0] * n)],
        "val": recipes[int(splits[0] * n):int((splits[0]+splits[1]) * n)],
        "test": recipes[int((splits[0]+splits[1]) * n):],
    }

    ing_tok = IngredientTokenizer.build(ing for ing, _ in splits_dict["train"])
    step_tok = StepTokenizer.build(steps for _, steps in splits_dict["train"])

    if sample:
        sizes = {"train": int(splits[0] * sample), "val": int(splits[1] * sample), "test": int(splits[2] * sample)}
        splits_dict = {name: data[:sizes[name]] for name, data in splits_dict.items()}

    loaders = {}
    for name, data in splits_dict.items():
        dataset = RecipeDataset(data, ing_tok, step_tok)
        loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=(name == "train"),
                                   collate_fn=dataset.collate)
    return loaders, ing_tok, step_tok

if __name__ == "__main__":
    loaders, ing_tok, step_tok = get_dataloaders(batch_size=4, sample=1000, splits=[8,1,1])
    print("vocab: ", len(ing_tok), len(step_tok))
    print({name: len(loader.dataset) for name, loader in loaders.items()})

    src, src_mask, tgt, tgt_mask = next(iter(loaders["train"]))
    print("src: ", src.shape, "; tgt: ", tgt.shape)
