from transformers import pipeline
import json

class NLPParser:
    def __init__(self):
        print("Loading NLP intent parser...")
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )
        print("NLP parser ready.")

    def parse(self, user_text: str) -> dict:
        """
        Takes raw user text and returns structured intent scores.
        Example output:
        {
          "occasion":  {"wedding": 0.82, "casual": 0.10, ...},
          "style":     {"ethnic": 0.91, "western": 0.05, ...},
          "formality": {"formal": 0.74, "casual": 0.26},
          "season":    {"summer": 0.60, "winter": 0.20, ...},
          "top_occasion": "wedding",
          "top_style":    "ethnic",
          "raw_query":    user_text
        }
        """
        results = {}

        # ── Occasion ──────────────────────────────────────────────
        occasion_labels = [
            "wedding", "party", "casual everyday",
            "office formal", "beach vacation", "festival ethnic"
        ]
        occ = self.classifier(user_text, candidate_labels=occasion_labels)
        results["occasion"] = dict(zip(occ["labels"], occ["scores"]))
        results["top_occasion"] = occ["labels"][0]

        # ── Style ─────────────────────────────────────────────────
        style_labels = [
            "ethnic traditional", "western modern",
            "indo-western fusion", "formal business", "casual streetwear"
        ]
        sty = self.classifier(user_text, candidate_labels=style_labels)
        results["style"] = dict(zip(sty["labels"], sty["scores"]))
        results["top_style"] = sty["labels"][0]

        # ── Formality ─────────────────────────────────────────────
        formality_labels = ["very formal elegant", "smart casual", "very casual relaxed"]
        frm = self.classifier(user_text, candidate_labels=formality_labels)
        results["formality"] = dict(zip(frm["labels"], frm["scores"]))

        # ── Season ────────────────────────────────────────────────
        season_labels = ["summer light breathable", "winter warm heavy", "all season"]
        sea = self.classifier(user_text, candidate_labels=season_labels)
        results["season"] = dict(zip(sea["labels"], sea["scores"]))

        results["raw_query"] = user_text
        return results


if __name__ == "__main__":
    parser = NLPParser()

    test_queries = [
        "ethnic outfit for a wedding, not too heavy",
        "casual jeans and tshirt for college",
        "something formal for office meeting",
        "light summer dress for beach vacation",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-" * 50)
        result = parser.parse(query)
        print(f"  Top occasion : {result['top_occasion']}")
        print(f"  Top style    : {result['top_style']}")
        print(f"  Formality    : {list(result['formality'].keys())[0]}")
        print(f"  Season       : {list(result['season'].keys())[0]}")