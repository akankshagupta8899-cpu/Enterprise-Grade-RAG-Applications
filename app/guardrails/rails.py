
import logfire

from app.guardrails.input_validation import (
    validate_user_input,
    BLOCK_MESSAGE,
)


def initialize_rails() -> None:
    """
    Initialize the deterministic guardrails layer.

    NeMo's LLM-based intent generation is intentionally
    excluded from the request path.

    Deterministic rules will be handled without an
    additional LLM call.
    """

    logfire.info(
        "🛡️ Input Security Validation Initialized",
        component="input_guardrails",
        validation_type="deterministic",
        llm_required=False,
        engine="Python",
    )


def guard(message: str) -> tuple[bool, str | None]:
    """
    Validate user input using deterministic security checks.

    Returns:
        (True, block_message) -> Suspicious input detected.
        (False, None)         -> Input passed validation.
    """

    # Layer 1: Deterministic input validation
    is_suspicious, reason = validate_user_input(message)

    if is_suspicious:
        logfire.warning(
            "🚫 Request blocked by deterministic guardrails",
            reason=reason,
            query=message[:100] if isinstance(message, str) else "",
        )

        return True, BLOCK_MESSAGE

    logfire.info(
        "✅ Deterministic input validation passed."
    )

    return False, None
