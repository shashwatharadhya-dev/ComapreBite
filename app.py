"""CompareBite Flask Server connecting UI/index.html to the RAG & Guardrail Backend."""

import re
from pathlib import Path
from typing import Optional, Tuple
from flask import Flask, jsonify, request, send_from_directory

from src.comparison import compare_restaurants
from src.guardrails import validate_user_question


UI_DIR = Path(__file__).resolve().parent / "UI"
app = Flask(__name__, static_folder=str(UI_DIR))


def extract_restaurant_pair(question: str) -> Optional[Tuple[str, str]]:
    """Extract two restaurant names from natural-language comparison queries."""
    q = question.strip()
    # Pattern 1: "Compare <A> and <B> [for ...]"
    m = re.search(
        r"compare\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)(?:\s+for\s+.+|[?.!]|$)",
        q,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip(" ,."), m.group(2).strip(" ,.")

    # Pattern 2: "<A> vs <B> [for ...]" or "<A> or <B> [for ...]"
    m2 = re.search(
        r"^(.+?)\s+(?:vs\.?|versus|or)\s+(.+?)(?:\s+for\s+.+|[?.!]|$)",
        q,
        flags=re.IGNORECASE,
    )
    if m2:
        return m2.group(1).strip(" ,."), m2.group(2).strip(" ,.")

    return None


@app.get("/")
def index():
    """Serve the Google Stitch UI."""
    return send_from_directory(UI_DIR, "index.html")


@app.get("/api/health")
def health():
    """Simple health check endpoint."""
    return jsonify({"status": "ok", "service": "CompareBite"})


@app.post("/api/compare")
def api_compare():
    """Validate input, retrieve reviews, generate Groq comparison, and validate output."""
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()

    input_check = validate_user_question(question)
    if not input_check["allowed"]:
        return jsonify({"ok": False, "error": input_check["message"], "reason": input_check["reason"]}), 400

    pair = extract_restaurant_pair(question)
    if not pair:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Please specify two restaurants to compare, e.g., 'Compare Mane Thindi and Bengaluru Coffee House for breakfast.'",
                    "reason": "missing_restaurant_pair",
                }
            ),
            400,
        )

    rest_a, rest_b = pair
    try:
        result = compare_restaurants(
            rest_a_name=rest_a,
            rest_b_name=rest_b,
            user_context=question,
        )
        return jsonify(
            {
                "ok": True,
                "question": question,
                "restaurant_a": result["retrieval"]["restaurant_a"] if result.get("retrieval") else None,
                "restaurant_b": result["retrieval"]["restaurant_b"] if result.get("retrieval") else None,
                "analysis": result.get("analysis", ""),
                "guardrail": result.get("guardrail", {}),
            }
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc), "reason": "validation_error"}), 404
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Comparison failed: {exc}", "reason": "server_error"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
