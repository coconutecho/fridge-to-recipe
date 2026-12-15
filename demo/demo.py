"""Demo: image -> detected ingredients -> recipe."""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "detection"))

from detect import DEFAULT_WEIGHTS, detect, save_annotated

import recipe_model

# Recipe generator
if recipe_model.available():
    GENERATOR = "transformer"
    generate = recipe_model.generate
else:
    GENERATOR = "placeholder"

    def generate(ingredients):
        return f"[PLACEHOLDER: recipe model not found] Ingredients: {', '.join(ingredients)}"


def run(image, conf, weights, save_dir=None):
    print("=" * 60)
    print(f"Image: {image}")
    ingredients = detect(image, conf=conf, weights=weights)
    print(f"Detected ingredients ({len(ingredients)}): {', '.join(ingredients) or '(none)'}")
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        out = Path(save_dir) / f"{Path(image).stem}_detected.jpg"
        save_annotated(image, out, conf=conf, weights=weights)
        print(f"Annotated image: {out}")
    if not ingredients:
        print("No ingredients found - try a lower --conf or a clearer photo.")
        return
    print(f"\nRecipe ({GENERATOR}):")
    recipe = generate(ingredients)
    print(recipe)
    if GENERATOR == "transformer":
        known = recipe_model.known_ingredients(ingredients)
        used = round(recipe_model.coverage(known, recipe) * len(known))
        print(f"\nIngredients used in the recipe: {used}/{len(known)}")


def main():
    p = argparse.ArgumentParser(description="Fridge-to-recipe demo")
    p.add_argument("images", nargs="+")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--save-dir", default=None, help="folder for annotated images")
    args = p.parse_args()
    for image in args.images:
        run(image, args.conf, args.weights, args.save_dir)


if __name__ == "__main__":
    main()
