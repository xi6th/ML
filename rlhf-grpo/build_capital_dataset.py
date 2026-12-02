"""Mines a verified (country -> capital) dataset from the Wikipedia search
index, for use as the reward signal in grpo_finetune.py. Every pair is
confirmed by the same majority-vote regex extraction used in
rag_sample.py's extract_capital_answer, so the "ground truth" here is
grounded in real corpus text rather than the author's own general knowledge
— countries the corpus doesn't unambiguously state a capital for are simply
dropped instead of guessed.

Usage:
    python rlhf/build_capital_dataset.py
    -> writes rlhf/capital_facts.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "transformer-from-scratch"))
from rag_sample import extract_capital_answer  # noqa: E402

# Sovereign states, common English Wikipedia article-title form. Only used as
# query seeds — each one is independently verified against the corpus below,
# so a wrong or outdated entry here just gets dropped, not trusted blindly.
COUNTRIES = [
    "Afghanistan", "Albania", "Algeria", "Angola", "Argentina", "Armenia",
    "Australia", "Austria", "Azerbaijan", "Bahrain", "Bangladesh", "Belarus",
    "Belgium", "Belize", "Benin", "Bhutan", "Bolivia", "Botswana", "Brazil",
    "Bulgaria", "Burundi", "Cambodia", "Cameroon", "Canada", "Chad", "Chile",
    "China", "Colombia", "Croatia", "Cuba", "Cyprus", "Czech Republic",
    "Denmark", "Ecuador", "Egypt", "Estonia", "Ethiopia", "Finland", "France",
    "Gabon", "Gambia", "Georgia (country)", "Germany", "Ghana", "Greece",
    "Guatemala", "Guinea", "Guyana", "Haiti", "Honduras", "Hungary",
    "Iceland", "India", "Indonesia", "Iran", "Iraq", "Ireland", "Israel",
    "Italy", "Jamaica", "Japan", "Jordan", "Kazakhstan", "Kenya", "Kuwait",
    "Laos", "Latvia", "Lebanon", "Lesotho", "Liberia", "Libya", "Lithuania",
    "Luxembourg", "Madagascar", "Malawi", "Malaysia", "Maldives", "Mali",
    "Malta", "Mexico", "Moldova", "Mongolia", "Morocco", "Mozambique",
    "Myanmar", "Namibia", "Nepal", "Netherlands", "New Zealand", "Nicaragua",
    "Niger", "Nigeria", "North Korea", "Norway", "Oman", "Pakistan",
    "Panama", "Paraguay", "Peru", "Philippines", "Poland", "Portugal",
    "Qatar", "Romania", "Russia", "Rwanda", "Senegal", "Serbia",
    "Sierra Leone", "Singapore", "Slovakia", "Slovenia", "Somalia",
    "South Africa", "South Korea", "Spain", "Sri Lanka", "Sudan", "Sweden",
    "Switzerland", "Syria", "Taiwan", "Tanzania", "Thailand", "Togo",
    "Tunisia", "Turkey", "Uganda", "Ukraine", "United Arab Emirates",
    "United Kingdom", "United States", "Uruguay", "Uzbekistan", "Venezuela",
    "Vietnam", "Yemen", "Zambia", "Zimbabwe",
]


# Found wrong or truncated on manual review of the extractor's output —
# regex-based proximity extraction is not perfectly reliable (it can slice a
# name off at the character-window boundary, or pick up a nearby but
# unrelated "capital" mention), so every automatically confirmed entry was
# spot-checked against known facts before this dataset feeds an RL reward
# signal. Excluded rather than silently kept:
#   Denmark: extracted "Aalborg" — wrong, Copenhagen is correct.
#   Guyana, Haiti, Moldova, Yemen: extracted answer was truncated mid-word
#   ("Geor", "Port", "Chi", "Sana" instead of Georgetown/Port-au-Prince/
#   Chișinău/Sana'a).
#   Tunisia: extracted "Located" — a regex mismatch, not a place name.
#   Tanzania: extracted "Dar" — truncated, and wrong regardless (the actual
#   capital is Dodoma, not Dar es Salaam).
#   Philippines: extracted "Quezon City" — that was the capital 1948-1976;
#   the current capital is Manila.
MANUAL_EXCLUDE = {
    "Denmark", "Guyana", "Haiti", "Moldova", "Yemen",
    "Tunisia", "Tanzania", "Philippines",
}


def main():
    db_path = str(Path(__file__).resolve().parent.parent / "transformer-from-scratch" / "data" / "wikipedia" / "wiki_index.db")
    out_path = Path(__file__).parent / "capital_facts.json"

    verified = []
    for country in COUNTRIES:
        clean_name = country.split(" (")[0]
        if clean_name in MANUAL_EXCLUDE:
            print(f"SKIP {clean_name:20s} -> excluded on manual review, see MANUAL_EXCLUDE")
            continue
        result = extract_capital_answer(db_path, country)
        if result:
            answer, source = result
            verified.append({"country": clean_name, "capital": answer, "source": source})
            print(f"OK   {clean_name:20s} -> {answer}")
        else:
            print(f"SKIP {clean_name:20s} -> no confident extraction")

    out_path.write_text(json.dumps(verified, indent=2))
    print(f"\n{len(verified)}/{len(COUNTRIES)} confirmed -> {out_path}")


if __name__ == "__main__":
    main()
