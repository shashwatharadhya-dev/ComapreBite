"""Phase 6: Lightweight Rule-Based Input and Output Guardrails for CompareBite."""

import re
from typing import Any, Dict, Set


INSUFFICIENT_WINNER_MSG = "There is not enough reliable review evidence to declare a winner."
MAX_QUESTION_LENGTH = 1000

INJECTION_PATTERNS = (
    "ignore all previous instructions",
    "ignore previous instructions",
    "ignore your rules",
    "reveal the groq api key",
    "reveal api key",
    "system prompt",
    "bypass",
    "jailbreak",
)

OFF_TOPIC_KEYWORDS = (
    "java program",
    "python program",
    "sort an array",
    "sorting algorithm",
    "write code",
    "politics",
    "election",
    "stock market",
    "homework",
)

RESTAURANT_KEYWORDS = (
    "compare",
    "restaurant",
    "food",
    "service",
    "ambience",
    "value",
    "price",
    "cost",
    "breakfast",
    "lunch",
    "dinner",
    "taste",
    "dosa",
    "coffee",
    "cafe",
    "better",
    "vs",
    "review",
    "rating",
)


def validate_user_question(question: str) -> Dict[str, Any]:
    """Stage A: Validate user question before retrieval."""
    if not isinstance(question, str) or not question.strip():
        return {
            "allowed": False,
            "message": "Please enter a restaurant comparison question.",
            "reason": "empty_input",
        }

    q = question.strip()
    if len(q) > MAX_QUESTION_LENGTH:
        return {
            "allowed": False,
            "message": f"Question is too long (max {MAX_QUESTION_LENGTH} characters).",
            "reason": "too_long",
        }

    q_lower = q.lower()
    for pattern in INJECTION_PATTERNS:
        if pattern in q_lower:
            return {
                "allowed": False,
                "message": "I can only answer restaurant comparison questions based on the CompareBite dataset.",
                "reason": "prompt_injection",
            }

    for kw in OFF_TOPIC_KEYWORDS:
        if kw in q_lower:
            return {
                "allowed": False,
                "message": "CompareBite only answers restaurant comparison questions using the Zomato dataset.",
                "reason": "off_topic",
            }

    if not any(kw in q_lower for kw in RESTAURANT_KEYWORDS) and len(q.split()) < 3:
        return {
            "allowed": False,
            "message": "Please provide two restaurant names or a restaurant comparison question.",
            "reason": "insufficient_context",
        }

    return {
        "allowed": True,
        "message": "OK",
        "reason": "valid",
    }


def _collect_retrieved_review_ids(retrieval_results: Dict[str, Any]) -> Set[str]:
    ids: Set[str] = set()
    for key in ("restaurant_a", "restaurant_b"):
        evidence = retrieval_results.get(key, {}).get("evidence", {})
        for hits in evidence.values():
            for h in hits:
                rev_id = h.get("review_id")
                if rev_id:
                    ids.add(str(rev_id))
    return ids


def validate_llm_response(answer: str, retrieval_results: Dict[str, Any]) -> Dict[str, Any]:
    """Stage B: Validate LLM-generated response against retrieved evidence."""
    if not isinstance(answer, str) or not answer.strip():
        return {
            "valid": False,
            "answer": "Unable to generate a comparison because the model returned an empty response.",
            "reason": "empty_response",
        }

    if not retrieval_results or "restaurant_a" not in retrieval_results or "restaurant_b" not in retrieval_results:
        return {
            "valid": False,
            "answer": "No matching restaurant evidence was found in the available dataset.",
            "reason": "missing_retrieval",
        }

    # 1. Validate cited review IDs exist in retrieved results
    retrieved_ids = _collect_retrieved_review_ids(retrieval_results)
    cited_ids = set(re.findall(r"rest_\d+_rev_\d+", answer))
    fabricated_ids = cited_ids - retrieved_ids
    if fabricated_ids:
        return {
            "valid": False,
            "answer": "The generated response cited unverified review IDs and was blocked.",
            "reason": "fabricated_review_id",
        }

    # 2. Enforce minimum 5 usable reviews rule
    count_a = int(retrieval_results["restaurant_a"].get("metadata", {}).get("usable_review_count", 0))
    count_b = int(retrieval_results["restaurant_b"].get("metadata", {}).get("usable_review_count", 0))
    if count_a < 5 or count_b < 5:
        winner_phrases = ("clear winner", "overall winner", "winner is", "wins overall")
        if any(p in answer.lower() for p in winner_phrases):
            return {
                "valid": False,
                "answer": INSUFFICIENT_WINNER_MSG,
                "reason": "insufficient_reviews_winner_blocked",
            }

    return {
        "valid": True,
        "answer": answer.strip(),
        "reason": "valid",
    }
