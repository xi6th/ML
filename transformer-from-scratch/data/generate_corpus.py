"""Generates a synthetic general-purpose text corpus for training a toy language model.

Combines topic vocabularies with sentence templates to produce varied,
grammatical paragraphs across many subjects (nature, technology, food,
travel, science, daily life, emotions, history, sports).
"""
import argparse
import random

SUBJECTS = [
    "the scientist", "a young engineer", "the old fisherman", "my grandmother",
    "the curious child", "a traveling merchant", "the quiet librarian",
    "an ambitious student", "the village baker", "a lone astronaut",
    "the wandering poet", "a skilled carpenter", "the tired farmer",
    "a brave firefighter", "the local historian", "a cheerful musician",
]

VERBS = [
    "discovered", "carefully examined", "quickly assembled", "patiently studied",
    "accidentally broke", "proudly presented", "slowly repaired", "eagerly explored",
    "thoughtfully described", "gently placed", "boldly questioned", "finally understood",
]

OBJECTS = [
    "an ancient map", "the broken engine", "a strange signal", "the wooden boat",
    "a forgotten letter", "the glowing crystal", "a rusty telescope", "the old manuscript",
    "a tangled network of wires", "the abandoned lighthouse", "a small wooden box",
    "the underground river", "a mysterious algorithm", "the family recipe",
]

PLACES = [
    "near the harbor", "deep in the forest", "on top of the mountain",
    "inside the old library", "beside the river", "at the edge of town",
    "under the bright stars", "within the crowded market", "along the coastline",
    "beneath the ancient bridge", "across the wide desert", "in the quiet valley",
]

REASONS = [
    "because the weather had changed suddenly",
    "since nobody else was willing to try",
    "after months of careful preparation",
    "even though the odds seemed impossible",
    "while the rest of the town was sleeping",
    "because curiosity finally won over caution",
    "after receiving an unexpected message",
    "since the old records hinted at something important",
]

FOLLOWUPS = [
    "It changed everything that came after.",
    "No one could have predicted what happened next.",
    "The discovery was kept secret for many years.",
    "Word of it spread quickly through the town.",
    "It took a long time to understand why it mattered.",
    "The story was later written down in a small journal.",
    "Some say the effects are still felt today.",
    "It became a lesson that was never forgotten.",
    "The details were argued about for decades.",
    "Few believed it at first, but the evidence was clear.",
]

TOPIC_FACTS = [
    "Photosynthesis allows plants to convert sunlight into chemical energy.",
    "The Pacific Ocean is the largest and deepest ocean on Earth.",
    "A neural network learns patterns by adjusting the weights between its neurons.",
    "Bread rises because yeast produces carbon dioxide as it ferments sugar.",
    "The Roman Empire once stretched across three continents.",
    "Migratory birds use the position of the sun and stars to navigate.",
    "Volcanic eruptions can enrich the surrounding soil with valuable minerals.",
    "Computers store information using sequences of binary digits.",
    "Coral reefs support an enormous diversity of marine life.",
    "The invention of the printing press dramatically increased literacy rates.",
    "Glaciers slowly carve valleys as they move across the landscape.",
    "Honeybees communicate the location of food through a waggle dance.",
    "The human heart beats roughly one hundred thousand times each day.",
    "Deserts can experience extreme temperature swings between day and night.",
    "Early sailors used the stars to chart their course across open water.",
    "Mushrooms are often more closely related to animals than to plants.",
    "The speed of light is the fastest speed possible in the universe.",
    "Ancient trade routes connected distant cultures long before modern travel.",
    "Rainforests generate a significant portion of the planet's oxygen.",
    "Musical rhythm can influence heart rate and emotional state.",
]

WEATHER = [
    "A cold wind swept through the streets that morning.",
    "Rain fell steadily throughout the afternoon.",
    "The sky turned a deep orange as the sun began to set.",
    "Snow blanketed the rooftops overnight.",
    "A warm breeze carried the scent of fresh bread from the bakery.",
    "Thick fog rolled in from the sea just before dawn.",
    "Thunder rumbled in the distance as clouds gathered overhead.",
    "The first frost of the season covered the fields in white.",
]


def make_sentence(rng: random.Random) -> str:
    subject = rng.choice(SUBJECTS)
    verb = rng.choice(VERBS)
    obj = rng.choice(OBJECTS)
    place = rng.choice(PLACES)
    reason = rng.choice(REASONS)
    sentence = f"{subject.capitalize()} {verb} {obj} {place}, {reason}."
    return sentence


def make_paragraph(rng: random.Random, min_sentences: int = 3, max_sentences: int = 6) -> str:
    n = rng.randint(min_sentences, max_sentences)
    sentences = [make_sentence(rng) for _ in range(n)]
    if rng.random() < 0.5:
        sentences.append(rng.choice(FOLLOWUPS))
    if rng.random() < 0.3:
        sentences.insert(rng.randint(0, len(sentences)), rng.choice(WEATHER))
    if rng.random() < 0.4:
        sentences.append(rng.choice(TOPIC_FACTS))
    return " ".join(sentences)


def generate_corpus(rng: random.Random, num_paragraphs: int) -> str:
    paragraphs = [make_paragraph(rng) for _ in range(num_paragraphs)]
    return "\n\n".join(paragraphs) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/corpus.txt", help="Output text file path")
    parser.add_argument("--paragraphs", type=int, default=12000, help="Number of paragraphs to generate")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for reproducibility")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    text = generate_corpus(rng, args.paragraphs)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Wrote {len(text):,} characters ({args.paragraphs:,} paragraphs) to {args.out}")


if __name__ == "__main__":
    main()
