#!/usr/bin/env python3
"""Lit la colonne 'completion' d'un fichier parquet et l'ecrit en txt
'prompt ||| reply'.

Installation :  pip install pyarrow
Utilisation  :  python parquet_vers_txt.py train_sft-00000-of-00001.parquet
"""
import argparse
import re
import unicodedata

import pyarrow.parquet as pq

SEP = "|||"

CONTRACTIONS = [
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bshan't\b", "shall not"),
    (r"\blet's\b", "let us"),
    (r"n't\b", " not"),
    (r"\bi'm\b", "i am"),
    (r"'re\b", " are"),
    (r"'ve\b", " have"),
    (r"'ll\b", " will"),
    (r"'d (?=been\b|better\b|got\b)", " had "),
    (r"'d\b", " would"),
    (r"\b(it|that|what|there|here|who|where|how|he|she)'s (?=been\b|got\b)", r"\1 has "),
    (r"\b(it|that|what|there|here|who|where|how|he|she)'s\b", r"\1 is"),
]


def normalize(text):
    """Met un texte dans le style du corpus : 'hi ! how can i help you ?'"""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u2014", " , ").replace("\u2013", "-")
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode().lower()
    for pattern, repl in CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    text = text.replace("e.g.", "for example").replace("i.e.", "that is")
    text = text.replace(SEP, " ").replace("|", " ")
    text = re.sub(r'["()\[\]{}*_`#]', " ", text)       # guillemets, markdown
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)      # apostrophes-guillemets
    text = re.sub(r" - |[;:](?!\d)", " , ", text)
    text = re.sub(r"([!?])", r" \1 ", text)
    text = re.sub(r"(?<!\d)([.,])|([.,])(?!\d)",       # garde 2.5 et 1,236
                  lambda m: f" {m.group(1) or m.group(2)} ", text)
    text = " ".join(text.split())
    return re.sub(r"(, )+(?=[.,!?])", "", text)


def pairs_from(completion):
    """Decoupe 'User: ... AI: ...' en paires (question, reponse)."""
    parts = re.split(r"(?m)^\s*(User|AI)\s*:", completion)
    turns = list(zip(parts[1::2], parts[2::2]))
    for (role_a, a), (role_b, b) in zip(turns, turns[1:]):
        if role_a == "User" and role_b == "AI":
            yield normalize(a), normalize(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fichiers", nargs="+", help="fichier(s) .parquet")
    ap.add_argument("-o", "--output", default="corpus_hf.txt")
    args = ap.parse_args()

    pairs = {}                      # prompt -> reponse (1re occurrence)
    for path in args.fichiers:
        table = pq.read_table(path, columns=["completion"])
        for completion in table.column("completion").to_pylist():
            for prompt, reply in pairs_from(completion or ""):
                if prompt and reply:
                    pairs.setdefault(prompt, reply)

    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write("# prompt ||| reply        (one pair per line, '#' = comment)\n")
        for prompt, reply in pairs.items():
            f.write(f"{prompt} {SEP} {reply}\n")

    print(f"{len(pairs)} paires ecrites dans {args.output}")


if __name__ == "__main__":
    main()
