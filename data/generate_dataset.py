"""
Reproducible generator for the bundled SmartClassifier dataset.

Rationale
---------
The project ships with a small, self-contained text classification dataset
(`data/dataset.csv`) instead of depending on a network download at train time
(no internet access is required to reproduce it). The sentences are generated
from hand-written templates and vocabulary lists for five everyday news/text
categories, so the corpus is original, reproducible (fixed random seed) and
licensed for use in this project (see data/README.md).

Running this script regenerates data/dataset.csv from scratch:

    python data/generate_dataset.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

RANDOM_SEED = 42
SAMPLES_PER_CATEGORY = 90

# Fraction of sentences that borrow a generic, cross-category subject/tail
# instead of a category-specific one, and fraction of final rows whose label
# is deliberately flipped to a confusable neighbor. Real-world labeled text
# is never perfectly separable, so a little controlled noise keeps the
# evaluation (and the model comparison) meaningful instead of a trivial 100%.
GENERIC_PHRASE_RATE = 0.35
LABEL_NOISE_RATE = 0.05

GENERIC_SUBJECTS = [
    "the company", "the organization", "the local group", "officials",
    "the agency", "a spokesperson", "the committee", "representatives",
]
GENERIC_TAILS = [
    "according to a report published this week.",
    "in a statement issued on Monday.",
    "following months of internal discussion.",
    "as first reported by local media.",
    "in comments shared with reporters.",
    "after a series of internal reviews.",
]

# Categories that are plausible label-noise neighbors for one another
# (used to simulate realistic annotation mistakes rather than random noise).
CONFUSABLE_NEIGHBORS = {
    "Technology": "Business",
    "Business": "Technology",
    "Sports": "Entertainment",
    "Entertainment": "Sports",
    "Health": "Business",
}

CATEGORIES: dict[str, dict[str, list[str]]] = {
    "Technology": {
        "subjects": [
            "the startup", "the research lab", "the software company",
            "the open-source project", "the engineering team", "the tech giant",
            "the cloud provider", "a group of developers", "the chipmaker",
        ],
        "actions": [
            "released a new version of its {thing}",
            "announced a major update to its {thing}",
            "open-sourced its {thing}",
            "unveiled a next-generation {thing}",
            "patched a critical vulnerability in its {thing}",
            "migrated its {thing} to a new architecture",
            "shipped a redesigned {thing}",
            "is testing an experimental {thing}",
        ],
        "things": [
            "mobile app", "machine learning model", "cloud platform", "programming framework",
            "database engine", "operating system", "API gateway", "developer toolkit",
            "search algorithm", "data pipeline", "chip design", "web browser",
        ],
        "tails": [
            "ahead of its scheduled release next quarter.",
            "after months of internal testing.",
            "following feedback from early adopters.",
            "to improve performance and reduce latency.",
            "as part of its broader platform strategy.",
            "to better support enterprise customers.",
            "citing growing demand from developers.",
            "while continuing to invest in research.",
        ],
    },
    "Sports": {
        "subjects": [
            "the home team", "the national squad", "the defending champions",
            "the rookie striker", "the veteran coach", "the league",
            "the underdog club", "the all-star lineup", "the regional federation",
        ],
        "actions": [
            "secured a dramatic victory in the {thing}",
            "suffered a narrow defeat in the {thing}",
            "clinched the title after the {thing}",
            "announced a new signing ahead of the {thing}",
            "extended its winning streak in the {thing}",
            "was eliminated in the quarter-finals of the {thing}",
            "set a new record during the {thing}",
            "named a new captain before the {thing}",
        ],
        "things": [
            "championship final", "season opener", "playoff series", "qualifying match",
            "home fixture", "away tournament", "derby game", "league campaign",
            "cup competition", "relegation battle",
        ],
        "tails": [
            "in front of a sold-out stadium.",
            "despite missing several key players.",
            "after a tense final few minutes.",
            "to the delight of the home crowd.",
            "in what fans called an instant classic.",
            "thanks to a standout individual performance.",
            "after weeks of intense preparation.",
            "extending the rivalry for another season.",
        ],
    },
    "Business": {
        "subjects": [
            "the retail chain", "the manufacturing firm", "the regional bank",
            "the logistics company", "the startup's board", "the airline",
            "the energy company", "the supermarket group", "the insurance provider",
        ],
        "actions": [
            "reported higher-than-expected {thing}",
            "announced a restructuring of its {thing}",
            "raised fresh funding to expand its {thing}",
            "cut costs by streamlining its {thing}",
            "signed a new supply agreement for its {thing}",
            "warned investors about weakening {thing}",
            "completed the acquisition of a smaller {thing}",
            "revised its forecast for next year's {thing}",
        ],
        "things": [
            "quarterly earnings", "supply chain", "workforce", "product line",
            "market share", "operating margins", "distribution network", "pricing strategy",
            "regional operations", "revenue growth",
        ],
        "tails": [
            "according to a statement released this morning.",
            "as global demand continues to shift.",
            "amid rising costs across the sector.",
            "in a move welcomed by shareholders.",
            "following a review of its long-term strategy.",
            "as competition in the industry intensifies.",
            "citing stronger consumer spending.",
            "ahead of its next earnings call.",
        ],
    },
    "Health": {
        "subjects": [
            "the hospital network", "the public health agency", "the research team",
            "the pharmaceutical company", "the clinic", "the university medical center",
            "the health ministry", "the nonprofit organization", "the panel of doctors",
        ],
        "actions": [
            "published new guidelines on {thing}",
            "launched a public awareness campaign about {thing}",
            "completed a clinical trial focused on {thing}",
            "opened a new facility dedicated to {thing}",
            "reported a decline in cases linked to {thing}",
            "recommended additional screening for {thing}",
            "secured funding to study {thing}",
            "updated its protocols for managing {thing}",
        ],
        "things": [
            "seasonal flu prevention", "childhood nutrition", "mental health support",
            "chronic disease management", "vaccine distribution", "sleep disorders",
            "workplace wellness", "elderly care", "early cancer detection", "heart health",
        ],
        "tails": [
            "based on the latest clinical evidence.",
            "in collaboration with local health authorities.",
            "to reach underserved communities.",
            "following a multi-year research effort.",
            "as part of a broader prevention strategy.",
            "with support from national health officials.",
            "to help patients manage symptoms more effectively.",
            "after reviewing data from multiple regions.",
        ],
    },
    "Entertainment": {
        "subjects": [
            "the streaming service", "the production studio", "the independent director",
            "the pop artist", "the theater company", "the film festival",
            "the gaming studio", "the record label", "the television network",
        ],
        "actions": [
            "released the trailer for its upcoming {thing}",
            "announced the cast for its new {thing}",
            "postponed the premiere of its {thing}",
            "greenlit a sequel to its popular {thing}",
            "wrapped production on its latest {thing}",
            "revealed the soundtrack for its new {thing}",
            "won critical praise for its recent {thing}",
            "set a release date for its anticipated {thing}",
        ],
        "things": [
            "feature film", "television series", "music album", "stage production",
            "video game", "documentary", "animated special", "live tour",
            "streaming miniseries", "comedy special",
        ],
        "tails": [
            "ahead of its highly anticipated debut.",
            "after years of development.",
            "to generate buzz among fans.",
            "following strong early reviews.",
            "with a cast of both newcomers and veterans.",
            "drawing comparisons to past hits.",
            "after a series of delays.",
            "in what is expected to be a major release.",
        ],
    },
}


def build_sentence(rng: random.Random, cfg: dict[str, list[str]]) -> str:
    subject = rng.choice(GENERIC_SUBJECTS) if rng.random() < GENERIC_PHRASE_RATE else rng.choice(cfg["subjects"])
    action_template = rng.choice(cfg["actions"])
    thing = rng.choice(cfg["things"])
    tail = rng.choice(GENERIC_TAILS) if rng.random() < GENERIC_PHRASE_RATE else rng.choice(cfg["tails"])
    action = action_template.format(thing=thing)
    sentence = f"{subject.capitalize()} {action} {tail}"
    return sentence


def generate_rows(seed: int = RANDOM_SEED, per_category: int = SAMPLES_PER_CATEGORY) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    for label, cfg in CATEGORIES.items():
        seen: set[str] = set()
        while len(seen) < per_category:
            sentence = build_sentence(rng, cfg)
            if sentence not in seen:
                seen.add(sentence)
                rows.append((sentence, label))

    # Apply a small amount of reproducible label noise to confusable
    # neighbor categories, simulating realistic annotation imperfection.
    noisy_rows = []
    for text, label in rows:
        if rng.random() < LABEL_NOISE_RATE and label in CONFUSABLE_NEIGHBORS:
            noisy_rows.append((text, CONFUSABLE_NEIGHBORS[label]))
        else:
            noisy_rows.append((text, label))

    rng.shuffle(noisy_rows)
    return noisy_rows


def main() -> None:
    rows = generate_rows()
    out_path = Path(__file__).parent / "dataset.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
