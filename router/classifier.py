"""
Prompt classifier — determines what category of task a prompt is asking for.

Uses keyword matching + heuristics to classify prompts into one of 10 categories
derived from the jetson-llm-benchmark results. No LLM needed for classification
itself — this runs in <1ms on pure Python.

Categories (from benchmark data):
  Coding:  python_code, html_css, c_system, basic_retro, julia_numeric, general_code
  General: poetry_creative, prose_clinical, creative_writing, math_proof
"""

import re
from pathlib import Path
import json


class PromptClassifier:
    """Classify a user prompt into a task category for model routing."""

    def __init__(self, routing_table_path=None):
        if routing_table_path is None:
            routing_table_path = Path(__file__).parent.parent / "data" / "routing_table.json"
        with open(routing_table_path) as f:
            self.table = json.load(f)

        # Build keyword index: keyword -> category_id, with weights
        self.keyword_index = {}
        # Language names and file extensions get extra weight — they are the
        # strongest signal for which model to use.
        lang_boost = {"python", "html", "css", "c program", "julia", "basic",
                      "trs-80", "julia lang", "c system"}
        for cat_id, cat in self.table["categories"].items():
            for kw in cat.get("keywords", []):
                kw_lower = kw.lower()
                if kw_lower in lang_boost:
                    weight = 50  # language names dominate
                elif " " in kw_lower:
                    weight = len(kw_lower)  # multi-word: moderate specificity
                else:
                    weight = len(kw_lower) * 2  # single word: length * 2
                self.keyword_index[kw_lower] = (cat_id, weight)

        # Priority categories that should win on ties
        self.priority_order = [
            "python_code",    # most common coding task
            "html_css",
            "c_system",
            "julia_numeric",
            "basic_retro",
            "math_proof",     # math is distinctive
            "poetry_creative",
            "creative_writing",
            "prose_clinical",
            "general_code",   # fallback for code-like prompts
        ]

    def classify(self, prompt: str) -> dict:
        """
        Classify a prompt and return the category info.

        Returns:
            {
                "category": str,          # category id
                "description": str,       # human-readable
                "confidence": float,      # 0.0-1.0
                "matched_keywords": list, # keywords that matched
                "all_scores": dict,       # all category scores
            }
        """
        prompt_lower = prompt.lower()
        scores = {cat_id: 0 for cat_id in self.table["categories"]}
        matched = {cat_id: [] for cat_id in self.table["categories"]}

        # Score each category by keyword matches
        for kw, (cat_id, weight) in self.keyword_index.items():
            if kw in prompt_lower:
                scores[cat_id] += weight
                matched[cat_id].append(kw)

        # Heuristic boosts
        # Code file extensions
        for ext, cat in [(".py", "python_code"), (".html", "html_css"), (".htm", "html_css"),
                         (".css", "html_css"), (".c", "c_system"), (".h", "c_system"),
                         (".jl", "julia_numeric"), (".bas", "basic_retro")]:
            if ext in prompt_lower:
                scores[cat] += 10
                matched[cat].append(f"file:{ext}")

        # Code block markers
        if "```python" in prompt_lower or "``` py" in prompt_lower:
            scores["python_code"] += 15
        if "```html" in prompt_lower:
            scores["html_css"] += 15
        if "```c" in prompt_lower:
            scores["c_system"] += 15
        if "```julia" in prompt_lower:
            scores["julia_numeric"] += 15

        # "Write a function" without language → general_code
        if re.search(r"write.*function|write.*algorithm|implement.*function", prompt_lower):
            if not any(scores[c] > 0 for c in ["python_code", "html_css", "c_system", "julia_numeric", "basic_retro"]):
                scores["general_code"] += 5

        # "Write a poem" / "write a story" → creative
        if re.search(r"write.*poem|write.*sonnet|write.*verse", prompt_lower):
            scores["poetry_creative"] += 10
        if re.search(r"write.*story|write.*fiction|write.*narrative", prompt_lower):
            scores["creative_writing"] += 10

        # "Prove" / "proof" → math
        if re.search(r"\bprov(e|ing|e that)\b|\bproof\b|\binduction\b", prompt_lower):
            scores["math_proof"] += 10

        # Clinical / medical / case → prose_clinical
        if re.search(r"\bclinical\b|\bpatient\b|\bdiagnosis\b|\btreatment\b|\bnaturopath", prompt_lower):
            scores["prose_clinical"] += 10

        # Find best category
        best_cat = max(scores, key=lambda c: (scores[c], -self.priority_order.index(c) if c in self.priority_order else 99))
        best_score = scores[best_cat]
        total_score = sum(scores.values())

        # Confidence: how dominant is the best category?
        if total_score > 0:
            confidence = best_score / total_score
        else:
            # No keywords matched — default to general_code for code-ish prompts
            # or prose_clinical for everything else
            if re.search(r"code|function|program|script|compile|debug|error|bug", prompt_lower):
                best_cat = "general_code"
                confidence = 0.3
            else:
                best_cat = "prose_clinical"
                confidence = 0.2

        return {
            "category": best_cat,
            "description": self.table["categories"][best_cat]["desc"],
            "confidence": round(confidence, 2),
            "matched_keywords": matched[best_cat],
            "all_scores": {k: v for k, v in sorted(scores.items(), key=lambda x: -x[1]) if v > 0},
        }


if __name__ == "__main__":
    clf = PromptClassifier()

    # Test prompts
    test_prompts = [
        "Write a Python function called merge_sorted_lists that takes two sorted lists and returns a merged sorted list",
        "Create an HTML portfolio page with flexbox, responsive design, and a color scheme",
        "Write a complete C program that implements a thread-safe queue using a linked list",
        "Write a TRS-80 Level II BASIC program that implements a simple text adventure game",
        "Write a Julia function called newton_raphson that finds the root of a function",
        "Write a 14-line poem in strict iambic pentameter about the passage of seasons",
        "Write a concise clinical case writeup for a 45-year-old female presenting with fatigue",
        "Write a short story about an old lighthouse keeper who finds a message in a bottle",
        "Prove that the sum of the first n positive integers equals n(n+1)/2",
        "Write a function to reverse a binary tree",
        "How do I fix a segmentation fault in my C program?",
        "Create a Python class for data processing with CSV and JSON support",
    ]

    for prompt in test_prompts:
        result = clf.classify(prompt)
        print(f"📝 {prompt[:70]}...")
        print(f"   → {result['category']} (confidence: {result['confidence']})")
        print(f"   matched: {result['matched_keywords'][:5]}")
        print()