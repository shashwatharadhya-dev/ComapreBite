"""Unit tests for Phase 5: Prompts, Groq LLM Client, and Comparison."""

import pytest
from src.llm import GROQ_MODEL, MAX_COMPLETION_TOKENS, REASONING_EFFORT, TEMPERATURE, GroqLLMClient
from src.prompts import SYSTEM_PROMPT, build_comparison_prompt


def test_groq_config_constants() -> None:
    assert GROQ_MODEL == "openai/gpt-oss-20b"
    assert TEMPERATURE == 0.2
    assert MAX_COMPLETION_TOKENS == 500
    assert REASONING_EFFORT == "low"


def test_missing_api_key_raises(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(ValueError, match="GROQ_API_KEY is not configured"):
        GroqLLMClient(api_key="")


def test_build_comparison_prompt_includes_warning_for_low_reviews() -> None:
    sample_retrieval = {
        "restaurant_a": {
            "metadata": {
                "restaurant_id": "rest_00001",
                "name": "Mane Thindi",
                "location": "Jayanagar",
                "cuisines": "South Indian",
                "rest_type": "Quick Bites",
                "rating": 4.2,
                "votes": 100,
                "cost_for_two": 200,
                "usable_review_count": 3,
            },
            "evidence": {
                "food_quality": [
                    {
                        "review_id": "rest_00001_rev_001",
                        "review_rating": 4.0,
                        "review_text": "Crispy dosa!",
                    }
                ]
            },
        },
        "restaurant_b": {
            "metadata": {
                "restaurant_id": "rest_00002",
                "name": "Bengaluru Coffee House",
                "location": "Basavanagudi",
                "cuisines": "Cafe",
                "rest_type": "Cafe",
                "rating": 4.1,
                "votes": 80,
                "cost_for_two": 250,
                "usable_review_count": 10,
            },
            "evidence": {"food_quality": []},
        },
    }
    prompt = build_comparison_prompt(sample_retrieval, user_query="Compare for breakfast")
    assert "Fewer than 5 usable reviews" in prompt
    assert "rest_00001_rev_001" in prompt
    assert "Crispy dosa!" in prompt
    assert "Insufficient evidence" in SYSTEM_PROMPT
