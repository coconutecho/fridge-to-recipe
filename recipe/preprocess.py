# Clean RAW_recipes.csv down to recipes the YOLO detector can see (>75% match).
# recipes_clean contains 95,802 recipes
import ast
import csv
import gzip
import json
import os
import re
import sys
from functools import cache

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(REPO, "recipe", "data", "raw", "RAW_recipes.csv")
YOLO_YAML = os.path.join(REPO, "ingredients_local.yaml")
OUT_DIR = os.path.join(REPO, "recipe", "data", "processed")
MIN_MATCH = 0.75

with open(os.path.join(REPO, "recipe", "ingredient_mapping.yaml")) as f:
    mapping = yaml.safe_load(f)
CLASS_MERGE = mapping["class_merge"]
# aliases check 
ALIASES = mapping["aliases"]

# block phrases/seasonings that contain a class word but are not that item
BLOCKED = mapping["blocked"]


def normalize(text):
    text = text.lower().replace("-", " ").replace("_", " ")
    text = re.sub(r"[^a-z ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def singular(word):
    candidates = [word]
    if word.endswith("ies"):
        candidates.append(word[:-3] + "y")
    if word.endswith("ves"):
        candidates.append(word[:-3] + "f")
    if word.endswith("es"):
        candidates.append(word[:-2])
    if word.endswith("s"):
        candidates.append(word[:-1])
    return next((c for c in candidates if c in known_words), word)


@cache
def match_ingredient(raw):
#raw ingredient string into sorted YOLO classes
    raw = raw.lower().replace("half and half", "half_and_half")
    found = set()
    for part in re.split(r"\b(?:and|or|with)\b|&|/|,", raw):
        words = [singular(w) for w in normalize(part).split()]
        i = 0
        while i < len(words):
            for n in range(min(max_len, len(words) - i), 0, -1):
                key = tuple(words[i:i + n])
                if key in lookup:
                    if lookup[key]:
                        found.add(lookup[key])
                    i += n
                    break
            else:
                i += 1
    return sorted(found)


yolo_classes = []
in_names = False
with open(YOLO_YAML) as f:
    yaml_lines = f.read().splitlines()
for line in yaml_lines:
    if line.startswith("names:"):
        in_names = True
    elif in_names:
        m = re.match(r"^\s+\d+:\s*(.+)$", line)
        if not m:
            break
        yolo_classes.append(m.group(1).strip().strip("'\""))

targets = {}
for name in yolo_classes:
    if CLASS_MERGE.get(name, name) is not None:
        targets[normalize(name)] = CLASS_MERGE.get(name, name)
for phrase, target in ALIASES.items():
    targets[normalize(phrase)] = CLASS_MERGE.get(target, target)
for phrase in BLOCKED:
    targets[normalize(phrase)] = None

lookup = {}
for phrase, target in targets.items():
    words = phrase.split()
    lookup.setdefault(tuple(words), target)
    if words[-1].endswith("s"):
        lookup.setdefault(tuple(words[:-1] + [words[-1][:-1]]), target)
known_words = {w for key in lookup for w in key}
max_len = max(len(key) for key in lookup)

os.makedirs(OUT_DIR, exist_ok=True)
csv.field_size_limit(sys.maxsize)
seen = kept = 0
columns = ["id", "name", "minutes", "n_ingredients", "ingredients",
           "yolo_ingredients", "match_ratio", "n_steps", "steps", "tags",
           "description"]

with open(RAW_CSV, newline="", encoding="utf-8") as f_in, \
        gzip.open(os.path.join(OUT_DIR, "recipes_clean.csv.gz"), "wt", newline="", encoding="utf-8") as f_out:
    writer = csv.DictWriter(f_out, fieldnames=columns)
    writer.writeheader()
    for row in csv.DictReader(f_in):
        seen += 1
        ingredients = [i.strip() for i in ast.literal_eval(row["ingredients"]) if i.strip()]
        if not ingredients or not row["name"].strip():
            continue
        matches = [match_ingredient(i) for i in ingredients]
        ratio = sum(1 for m in matches if m) / len(ingredients)
        if ratio < MIN_MATCH:
            continue
        writer.writerow({
            "id": row["id"],
            "name": " ".join(row["name"].split()),
            "minutes": row["minutes"],
            "n_ingredients": len(ingredients),
            "ingredients": json.dumps(ingredients),
            "yolo_ingredients": json.dumps(sorted({c for m in matches for c in m})),
            "match_ratio": round(ratio, 3),
            "n_steps": row["n_steps"],
            "steps": json.dumps(ast.literal_eval(row["steps"])),
            "tags": json.dumps(ast.literal_eval(row["tags"])),
            "description": row["description"],
        })
        kept += 1

print(f"kept {kept} / {seen} recipes")
