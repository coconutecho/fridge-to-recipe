"""Map raw detector class names to clean ingredient names."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = REPO_ROOT / "ingredients_local.yaml"

# Duplicate class -> name used by the recipe model
RENAME = {
    "chilli": "chili",
    "eggs": "egg",
    "beans": "bean",
    "raddish": "radish",
    "greenapple": "apple",
    "green-salad": "salad",
    "yogurt-occluded": "yogurt",
}

# Classes to drop
DROP = {"-", "pot", "dairy"}

# Prepared foods and drinks
PREPARED = {
    "cake", "cake roll", "candy", "cookie", "biscuit", "pudding", "smoothie",
    "juice", "coffee", "tea", "liquor", "guacamole", "hash brown", "meatball",
    "rice_ball", "salad",
}


def load_raw_names(data_yaml=DATA_YAML):
    """Load class names from the dataset yaml."""
    import yaml
    with open(data_yaml) as f:
        return {int(k): v for k, v in yaml.safe_load(f)["names"].items()}


def clean_name(raw):
    """Return the clean name, or None if dropped."""
    if raw in DROP:
        return None
    return RENAME.get(raw, raw)


def clean_vocab(data_yaml=DATA_YAML):
    """Return the sorted list of clean names."""
    names = {clean_name(n) for n in load_raw_names(data_yaml).values()}
    return sorted(n for n in names if n is not None)


if __name__ == "__main__":
    vocab = clean_vocab()
    out = Path(__file__).resolve().parent / "vocab_detector_draft.txt"
    header = (
        "# Detector vocabulary (draft)\n"
        "# [prepared] = cooked food or drink\n"
    )
    lines = [f"{n}  [prepared]" if n in PREPARED else n for n in vocab]
    out.write_text(header + "\n".join(lines) + "\n")
    print(f"{len(load_raw_names())} raw classes -> {len(vocab)} clean names; wrote {out}")
