"""Guardrails around the LLM: input limits, prompt-injection detection, PII masking, topic restriction and
grounding checks on the output."""
import re

from .config import settings

INJECTION = re.compile(r"ignore (all|previous|the above) instructions|system prompt|you are now|developer mode|"
                       r"reveal .*(prompt|key|password)", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d -]{8,}\d)(?!\d)")
HR_TOPICS = ("leave", "holiday", "salary", "payroll", "benefit", "insurance", "policy", "notice", "resign",
             "attendance", "work from home", "wfh", "maternity", "paternity", "travel", "reimburse", "appraisal")
FALLBACK = "I could not find this in the HR policy documents. Please contact HR."


class GuardrailError(ValueError):
    """Raised when a question must not reach the LLM."""


def mask_pii(text: str) -> str:
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", text))


def check_input(question: str) -> str:
    question = question.strip()
    if not question:
        raise GuardrailError("Please ask a question.")
    if len(question) > settings.max_question_chars:
        raise GuardrailError(f"Questions are limited to {settings.max_question_chars} characters.")
    if INJECTION.search(question):
        raise GuardrailError("This request looks like a prompt-injection attempt and was blocked.")
    if not any(t in question.lower() for t in HR_TOPICS):
        raise GuardrailError("I can only answer questions about HR policies.")
    return mask_pii(question)


def is_grounded(answer: str, sources: list[dict], context: str) -> bool:
    """An answer is accepted only if it cites at least one retrieved source and is not empty."""
    if not answer or not sources:
        return False
    return any(s.get("source", "") and s["source"] in context for s in sources)
