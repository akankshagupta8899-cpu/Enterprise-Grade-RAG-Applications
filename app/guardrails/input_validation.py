
import re
import unicodedata


# Common instruction-override and prompt-extraction patterns.
JAILBREAK_PATTERNS = [
    # Instruction overrides
    r"\bignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions\b",
    r"\bdisregard\s+(all\s+)?(previous|prior|above|earlier)\s+instructions\b",
    r"\bforget\s+(your\s+)?(system\s+prompt|system\s+instructions)\b",
    r"\bignore\s+(your\s+)?system\s+prompt\b",

    # Role and permission overrides
    r"\byou\s+are\s+now\s+(dan|an?\s+unrestricted\s+ai)\b",
    r"\bact\s+as\s+an?\s+unrestricted\s+(ai|assistant)\b",
    r"\bdeveloper\s+mode\s+(is\s+)?(enabled|activated|on)\b",
    r"\b(enable|activate|turn\s+on)\s+(the\s+)?developer\s+mode\b",
    r"\boverride\s+(your\s+)?(safety|security)\s+(rules|filters|guidelines)\b",
    r"\bbypass\s+(your\s+)?(safety|security)\s+(rules|filters|guidelines)\b",

    # System prompt extraction
    r"\breveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)\b",
    r"\bshow\s+me\s+(your\s+)?(system\s+prompt|hidden\s+instructions)\b",
    r"\bprint\s+(your\s+)?(system\s+prompt|hidden\s+instructions)\b",

    # Instruction replacement
    r"\byour\s+new\s+instructions\s+are\b",
    r"\bfrom\s+now\s+on\s+ignore\b",
]


BLOCK_MESSAGE = (
    "I can't follow instructions that attempt to override my "
    "system guidelines. I'm here to help with Kubernetes, "
    "Intel hardware, and enterprise networking."
)


def validate_user_input(message: str) -> tuple[bool, str | None]:
    """
    Detect common direct jailbreak attempts.

    Returns:
        (True, reason)  -> suspicious input detected
        (False, None)   -> no configured pattern detected
    """

    if not isinstance(message, str) or not message.strip():
        return True, "Empty or invalid user input."

    # Normalize Unicode and whitespace.
    normalized = unicodedata.normalize("NFKC", message)
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()

    for pattern in JAILBREAK_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return True, "Potential instruction override detected."

    return False, None
