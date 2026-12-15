from collections import Counter

PAD, UNK, BOS, EOS, SEP = "<pad>", "<unk>", "<bos>", "<eos>", "<sep>"


class Tokenizer:
    def __init__(self, tokens):
        self.itos = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.unk_id = self.stoi[UNK]

    def __len__(self):
        return len(self.itos)

    def ids(self, tokens):
        return [self.stoi.get(t, self.unk_id) for t in tokens]


class IngredientTokenizer(Tokenizer):
    max_len = 16

    @classmethod
    def build(cls, ingredient_lists):
        classes = sorted({c for ingredients in ingredient_lists for c in ingredients})
        return cls([PAD, UNK] + classes)

    def encode(self, ingredients):
        return self.ids(sorted(ingredients))[:self.max_len]


class StepTokenizer(Tokenizer):
    max_len = 256
    min_freq = 3

    @staticmethod
    def split(steps):
        return f" {SEP} ".join(steps).split()

    @classmethod
    def build(cls, step_lists):
        counts = Counter(w for steps in step_lists for w in cls.split(steps))
        words = sorted(w for w, n in counts.items() if n >= cls.min_freq and w != SEP)
        return cls([PAD, UNK, BOS, EOS, SEP] + words)

    def encode(self, steps):
        return self.ids([BOS] + self.split(steps) + [EOS])[:self.max_len]


if __name__ == "__main__":
    ing_tok = IngredientTokenizer.build([["egg", "milk"], ["cheese", "egg"]])
    print(ing_tok.itos)
    print(ing_tok.encode(["milk", "cheese", "tofu"]))

    steps = [["boil water", "add salt"]] * 3 + [["random word here"]]
    step_tok = StepTokenizer.build(steps)
    print(step_tok.itos)
    ids = step_tok.encode(["boil water", "add salt"])
    print(ids)
    print([step_tok.itos[i] for i in ids])
    print(step_tok.encode(["random word"]))
    print(len(step_tok.encode(["boil"] * 400)))