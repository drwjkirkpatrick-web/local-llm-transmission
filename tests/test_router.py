"""
Tests for the Local LLM Transmission router.
Tests classification and model selection without needing GPU/model files.
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from router.classifier import PromptClassifier
from router.router import LocalLLMRouter, ModelConfig


class TestPromptClassifier:
    """Test prompt classification into task categories."""

    @pytest.fixture
    def classifier(self):
        return PromptClassifier()

    def test_python_code(self, classifier):
        result = classifier.classify(
            "Write a Python function called merge_sorted_lists that takes two sorted lists"
        )
        assert result["category"] == "python_code"
        assert result["confidence"] > 0.3

    def test_html_css(self, classifier):
        result = classifier.classify(
            "Create an HTML portfolio page with flexbox and responsive design"
        )
        assert result["category"] == "html_css"

    def test_c_system(self, classifier):
        result = classifier.classify(
            "Write a complete C program that implements a thread-safe queue using pthread"
        )
        assert result["category"] == "c_system"

    def test_basic_retro(self, classifier):
        result = classifier.classify(
            "Write a TRS-80 Level II BASIC program with GOTO and PRINT"
        )
        assert result["category"] == "basic_retro"

    def test_julia_numeric(self, classifier):
        result = classifier.classify(
            "Write a Julia function called newton_raphson for numerical computing"
        )
        assert result["category"] == "julia_numeric"

    def test_poetry(self, classifier):
        result = classifier.classify(
            "Write a 14-line poem in strict iambic pentameter about the seasons"
        )
        assert result["category"] == "poetry_creative"

    def test_prose_clinical(self, classifier):
        result = classifier.classify(
            "Write a concise clinical case writeup for a patient with fatigue and thyroid"
        )
        assert result["category"] == "prose_clinical"

    def test_creative_writing(self, classifier):
        result = classifier.classify(
            "Write a short story about a lighthouse keeper who finds a message in a bottle"
        )
        assert result["category"] == "creative_writing"

    def test_math_proof(self, classifier):
        result = classifier.classify(
            "Prove that the sum of the first n positive integers equals n(n+1)/2 by induction"
        )
        assert result["category"] == "math_proof"

    def test_general_code_fallback(self, classifier):
        result = classifier.classify(
            "Write a function to reverse a binary tree"
        )
        assert result["category"] in ("general_code", "python_code")

    def test_returns_matched_keywords(self, classifier):
        result = classifier.classify("Write a Python class with type hints")
        assert len(result["matched_keywords"]) > 0

    def test_returns_all_scores(self, classifier):
        result = classifier.classify("Write a Python function")
        assert "all_scores" in result
        assert "python_code" in result["all_scores"]


class TestModelSelection:
    """Test model selection based on routing mode."""

    @pytest.fixture
    def router(self):
        return LocalLLMRouter(mode="quality")

    def test_quality_mode_picks_best(self, router):
        config, result, tier = router.select_model(
            "Prove that the sum of first n integers is n(n+1)/2"
        )
        # Math proof best quality = DeepSeek R1 1.5B (Q=10)
        assert config.quality == 10
        assert config.thinking is True
        assert tier == "quality"

    def test_fast_mode_picks_fast(self, router):
        config, result, tier = router.select_model(
            "Write a Python function to sort a list",
            mode="fast"
        )
        assert config.speed >= 20.0  # Fast model
        assert tier == "fast"

    def test_auto_mode_complex_task(self, router):
        config, result, tier = router.select_model(
            "Prove by induction that 1+2+...+n = n(n+1)/2",
            mode="auto"
        )
        # Math proof is complex → quality tier
        assert config.quality >= 9
        assert tier == "quality"

    def test_auto_mode_simple_task(self, router):
        config, result, tier = router.select_model(
            "Create an HTML page with flexbox",
            mode="auto"
        )
        # HTML is not in complex_categories → fast tier
        assert config.speed >= 20.0
        assert tier == "fast"

    def test_thinking_model_has_jinja(self, router):
        config, result, tier = router.select_model(
            "Prove by induction that the sum of first n integers is n(n+1)/2"
        )
        if config.thinking:
            assert "--jinja" in config.extra_flags
            assert config.max_tokens >= 4000

    def test_thinking_model_reduced_ctx(self, router):
        config, result, tier = router.select_model(
            "Write a TRS-80 BASIC text adventure game"
        )
        # basic_retro quality tier = DeepSeek R1 7B (thinking, >2GB)
        if config.thinking and config.size_gb > 2.0:
            assert config.ctx == 2048

    def test_route_only(self, router):
        result = router.route_only("Write a Python function")
        assert "model" in result
        assert "category" in result
        assert "would_run" in result
        assert result["cloud_saved"] is True

    def test_all_categories_route(self, router):
        """Ensure all 10 categories have valid model selections."""
        test_prompts = {
            "python_code": "Write a Python function with type hints",
            "html_css": "Create an HTML page with CSS flexbox",
            "c_system": "Write a C program with pthread mutex",
            "basic_retro": "Write a TRS-80 BASIC program with GOTO",
            "julia_numeric": "Write a Julia function for newton-raphson",
            "general_code": "Write a function to reverse a binary tree",
            "poetry_creative": "Write a poem in iambic pentameter",
            "prose_clinical": "Write a clinical case writeup for a patient",
            "creative_writing": "Write a short story about a lighthouse",
            "math_proof": "Prove by induction that sum of n integers is n(n+1)/2",
        }
        for cat_id, prompt in test_prompts.items():
            config, result, tier = router.select_model(prompt)
            assert config is not None, f"No model for {cat_id}"
            assert config.quality >= 5, f"Low quality for {cat_id}: {config.quality}"


class TestMTPMode:
    """Test Maximum Throughput Priority mode — auto-switches to highest QS."""

    @pytest.fixture
    def router(self):
        return LocalLLMRouter(mode="mtp")

    def test_mtp_picks_highest_qs(self, router):
        """MTP should pick the model with the best QS = (quality × speed) / 10."""
        config, result, tier = router.select_model(
            "Write a Python function to sort a list"
        )
        # For python_code, the tiers are:
        #   fast:     Gemma 2 2B      Q=9,  24.9 t/s → QS=22.4
        #   quality:  DeepSeek R1 7B  Q=10, 6.5  t/s → QS=6.5
        #   trivial:  Gemma 3 1B      Q=8,  38.1 t/s → QS=30.5  ← winner
        expected_qs = (config.quality * config.speed) / 10
        # Verify this is the highest QS among all tiers
        cat = router.routing_table["categories"]["python_code"]
        for t in ("fast", "quality", "trivial"):
            if t in cat:
                other_qs = (cat[t]["quality"] * cat[t]["speed"]) / 10
                assert expected_qs >= other_qs, \
                    f"MTP picked {tier} (QS={expected_qs}) but {t} has QS={other_qs}"

    def test_mtp_is_fast(self, router):
        """MTP should always select a fast model (>= 20 tok/s)."""
        test_prompts = [
            "Write a Python function with type hints",
            "Create an HTML page with CSS flexbox",
            "Write a C program with pthread mutex",
            "Write a TRS-80 BASIC program with GOTO",
            "Write a Julia function for newton-raphson",
            "Write a function to reverse a binary tree",
            "Write a poem in iambic pentameter",
            "Write a clinical case writeup for a patient",
            "Write a short story about a lighthouse",
            "Prove by induction that sum of n integers is n(n+1)/2",
        ]
        for prompt in test_prompts:
            config, result, tier = router.select_model(prompt)
            assert config.speed >= 20.0, \
                f"MTP picked slow model {config.display} at {config.speed} tok/s"

    def test_mtp_tier_is_not_quality(self, router):
        """MTP should rarely pick the quality tier (which is slow DeepSeek)."""
        config, result, tier = router.select_model(
            "Prove by induction that sum of n integers is n(n+1)/2"
        )
        # Math proof quality = DeepSeek R1 1.5B (Q=10, 9.2 t/s, QS=9.2)
        # Math proof trivial = Gemma 3 1B (Q=6, 38.2 t/s, QS=22.9) ← winner
        assert tier != "quality", \
            f"MTP should not pick quality tier for speed (got {tier})"

    def test_mtp_route_only(self, router):
        result = router.route_only("Write a Python function")
        assert "model" in result
        assert result["cloud_saved"] is True
        # MTP should report the tier it picked
        assert result["mode"] in ("fast", "quality", "trivial")

    def test_mtp_poetry_picks_gemma2(self, router):
        """Poetry is the one category where Gemma 2 2B wins MTP (QS=22.6)."""
        config, result, tier = router.select_model(
            "Write a poem in strict iambic pentameter about the seasons"
        )
        # Poetry tiers:
        #   fast/quality: Gemma 2 2B  Q=9, 25.1 t/s → QS=22.6  ← winner
        #   trivial:      Gemma 3 1B  Q=5, 37.9 t/s → QS=18.9
        assert config.model_key == "gemma2:2b"
        assert tier in ("fast", "quality")  # both are Gemma 2 2B for poetry


if __name__ == "__main__":
    pytest.main([__file__, "-v"])