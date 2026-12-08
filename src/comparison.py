"""Phase 5 & 6: Restaurant Comparison Orchestrator with Guardrails."""

from typing import Any, Dict, Optional

from src.guardrails import validate_llm_response, validate_user_question
from src.llm import GroqLLMClient
from src.prompts import SYSTEM_PROMPT, build_comparison_prompt
from src.retrieval import retrieve_comparison_evidence


def compare_restaurants(
    rest_a_name: str,
    rest_b_name: str,
    user_context: str = "",
    loc_a: Optional[str] = None,
    loc_b: Optional[str] = None,
    llm_client: Optional[GroqLLMClient] = None,
) -> Dict[str, Any]:
    """Run Input Guardrail -> Phase 4 Retrieval -> Phase 5 Groq -> Output Guardrail."""
    question_to_check = user_context.strip() or f"Compare {rest_a_name} and {rest_b_name}"
    input_check = validate_user_question(question_to_check)
    if not input_check["allowed"]:
        return {
            "retrieval": None,
            "analysis": input_check["message"],
            "guardrail": input_check,
        }

    retrieval_result = retrieve_comparison_evidence(
        rest_a_name=rest_a_name,
        rest_b_name=rest_b_name,
        user_context=user_context,
        loc_a=loc_a,
        loc_b=loc_b,
    )
    prompt = build_comparison_prompt(retrieval_result, user_query=user_context)
    client = llm_client or GroqLLMClient()
    raw_analysis = client.generate(user_prompt=prompt, system_prompt=SYSTEM_PROMPT)

    output_check = validate_llm_response(raw_analysis, retrieval_result)
    return {
        "retrieval": retrieval_result,
        "analysis": output_check["answer"],
        "guardrail": output_check,
    }


def answer_followup(
    retrieval_result: Dict[str, Any],
    followup_question: str,
    llm_client: Optional[GroqLLMClient] = None,
) -> str:
    """Answer a follow-up question with input and output guardrails."""
    input_check = validate_user_question(followup_question)
    if not input_check["allowed"]:
        return input_check["message"]

    prompt = build_comparison_prompt(retrieval_result, user_query=followup_question)
    client = llm_client or GroqLLMClient()
    raw_answer = client.generate(user_prompt=prompt, system_prompt=SYSTEM_PROMPT)
    output_check = validate_llm_response(raw_answer, retrieval_result)
    return output_check["answer"]
