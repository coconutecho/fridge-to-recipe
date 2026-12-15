"""Generate a recipe with the Transformer team's generate.py."""
import re
import sys
from functools import lru_cache
from pathlib import Path

RECIPE_DIR = Path(__file__).resolve().parent.parent / "recipe"
RUN_DIR = RECIPE_DIR / "experiments" / "warmup_500"
sys.path.insert(0, str(RECIPE_DIR))


def available():
    """Check that generate.py and the real checkpoint (not a Git LFS pointer) are present."""
    checkpoint = RUN_DIR / "best.pt"
    return ((RECIPE_DIR / "generate.py").exists() and checkpoint.exists()
            and checkpoint.stat().st_size > 1_000_000)


@lru_cache(maxsize=1)
def load():
    """Import generate.py and cache its data and model loading between calls."""
    import generate as t2
    t2.get_dataloaders = lru_cache(maxsize=1)(t2.get_dataloaders)
    t2.load_model = lru_cache(maxsize=1)(t2.load_model)
    _, ing_tok, _ = t2.get_dataloaders()
    return t2, ing_tok


def known_ingredients(ingredients):
    """Keep the ingredients the recipe model has seen."""
    _, ing_tok = load()
    return [i for i in ingredients if i in ing_tok.stoi]


def generate(ingredients, beam_size=5, dedup=True):
    """Return numbered cooking steps for a list of ingredients."""
    t2, _ = load()
    known = known_ingredients(ingredients)
    if not known:
        return "None of these ingredients are in the recipe vocabulary."
    return t2.generate(known, beam_size=beam_size, dedup=dedup)


def coverage(ingredients, recipe):
    """Fraction of ingredients mentioned in the recipe (plural forms count)."""
    if not ingredients:
        return 0.0
    words = set(re.findall(r"[a-z]+", recipe.lower()))

    def forms(w):
        return {w, w + "s", w + "es", w[:-1] + "ies" if w.endswith("y") else w}

    used = [i for i in ingredients
            if all(forms(w) & words for w in re.findall(r"[a-z]+", i.lower()))]
    return len(used) / len(ingredients)
