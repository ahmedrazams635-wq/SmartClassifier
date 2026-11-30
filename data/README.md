# Dataset

`dataset.csv` (450 rows, 2 columns: `text`, `label`) is a small, self-contained
news-style text classification dataset covering five categories:

- Technology
- Sports
- Business
- Health
- Entertainment

## Source and licensing

The sentences are **synthetically generated** from original, hand-written
templates and vocabulary lists in `generate_dataset.py` — they are not scraped
or copied from any existing article, dataset, or publication. This avoids any
licensing ambiguity and means the dataset ships with the repository and needs
no network download to reproduce.

Each category has 90 unique generated sentences (450 total), created by
combining a subject, an action phrase, a topic noun, and a closing clause,
with a fixed random seed (`42`) for full reproducibility.

This design trades realism/scale for something a portfolio project actually
needs: a dataset that is small, free to redistribute, perfectly reproducible,
and still has enough lexical signal per category for TF-IDF + linear models
to learn a clearly separable decision boundary (see the evaluation results in
the main README).

## Regenerating

```bash
python data/generate_dataset.py
```

This overwrites `dataset.csv` deterministically.
