"""Constrained decoding engine.

This module builds the prompts sent to the language model and runs the
token-by-token constrained generation loop that turns a natural-language
request into a schema-compliant JSON function call.
"""
import json
from typing import Dict, List
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from src.tracker import (
    JSONTracker, STRING_UNLOCK, NUMBER_START_UNLOCK, NUMBER_CONT_UNLOCK,
    INTEGER_START_UNLOCK, INTEGER_CONT_UNLOCK
)
from src.schema import FunctionDefinition

VALID_NUM_START = set("0123456789.-+")
VALID_NUM_CONT = set("0123456789.eE+-")

VALID_INT_START = set("0123456789-+")
VALID_INT_CONT = set("0123456789eE+-")

DECISION_SENTINELS = {
    STRING_UNLOCK,
    NUMBER_START_UNLOCK,
    NUMBER_CONT_UNLOCK,
    INTEGER_START_UNLOCK,
    INTEGER_CONT_UNLOCK,
}


def _check_string_token(token_string: str, allowed_next: List[str]) -> bool:
    """Validate a string token, handling unescaped quotes and suffixes.

    Args:
        token_string (str): The token string to check.
        allowed_next (List[str]): List of allowed next patterns.

    Returns:
        bool: True if the string token is valid.
    """
    unescaped_quote_idx = -1
    escaped = False
    for i, char in enumerate(token_string):
        if escaped:
            escaped = False
        elif char == '\\':
            escaped = True
        elif char == '"':
            unescaped_quote_idx = i
            break

    if unescaped_quote_idx == -1:
        return True

    suffix = token_string[unescaped_quote_idx:]
    if suffix == '"':
        return True
    return False


def _check_numeric_token(token_string: str, sentinel: str) -> bool:
    """Validate numeric characters against specific sentinel rules.

    Args:
        token_string (str): The token string to check.
        sentinel (str): The numeric sentinel rule to apply.

    Returns:
        bool: True if the token strictly contains allowed numeric chars.
    """
    if sentinel == NUMBER_START_UNLOCK:
        return all(c in VALID_NUM_START for c in token_string)
    elif sentinel == NUMBER_CONT_UNLOCK:
        return all(c in VALID_NUM_CONT for c in token_string)
    elif sentinel == INTEGER_START_UNLOCK:
        return all(c in VALID_INT_START for c in token_string)
    elif sentinel == INTEGER_CONT_UNLOCK:
        return all(c in VALID_INT_CONT for c in token_string)
    return False


def token_is_allowed(
    token_string: str,
    allowed_next: List[str],
) -> bool:
    """Check if a token string is allowed based on the allowed next patterns.

    Args:
        token_string (str): The token string to check.
        allowed_next (List[str]): List of allowed next patterns or special
            tokens.

    Returns:
        bool: True if the token is allowed, False otherwise.
    """
    for allowed in allowed_next:
        if allowed == STRING_UNLOCK:
            if _check_string_token(token_string, allowed_next):
                return True
        elif allowed in DECISION_SENTINELS:
            if _check_numeric_token(token_string, allowed):
                return True
        else:
            if allowed.startswith(token_string):
                return True

    return False


def build_base_prompt(functions: List[FunctionDefinition]) -> str:
    """Build the static part of the prompt fed to the language model.

    Args:
        functions (List[FunctionDefinition]): A list of function definitions
            to include in the prompt.

    Returns:
        str: The static base prompt string.
    """
    formatted_functions = "\n".join(
        [f"- {f.name}: {f.description}" for f in functions]
    )

    # Added explicit regex examples to guide the 0.6B model
    prompt = (
        "System: You are a strict function-calling assistant. "
        "Choose the single best function from the list below "
        "to fulfill the prompt. "
        "Extract argument values and replacement strings EXACTLY "
        "as requested in the prompt. "
        "For regular expressions, strictly follow these exact formats "
        "and do NOT add capture groups (): \n"
        " - To match numbers: \\d+\n"
        " - To match vowels: [aeiouAEIOU]\n"
        " - To match specific whole words (e.g., 'cat'): \\bcat\\b\n\n"
        "Available Functions:\n"
        f"{formatted_functions}\n\n"
    )
    return prompt


def build_request_prompt(user_request: str) -> str:
    """Build the user-specific suffix of the prompt.

    Args:
        user_request (str): The specific user request or query.

    Returns:
        str: The formatted request prompt string.
    """
    safe_prompt = json.dumps(user_request)
    return f'{{"prompt": {safe_prompt}, "name": "'


def generate_json_for_prompt(
    model: Small_LLM_Model,
    vocab: Dict[int, str],
    tracker: JSONTracker,
    user_request: str,
    base_token_ids: List[int],
    verbose: bool = False,
) -> str:
    """Run the constrained decoding loop for a single user request.

    Args:
        model (Small_LLM_Model): The language model to use for generation.
        vocab (Dict[int, str]): The vocabulary mapping token IDs to strings.
        tracker (JSONTracker): The tracker enforcing JSON structure.
        user_request (str): The user prompt or request.
        base_token_ids (List[int]): The base prompt's token IDs.
        verbose (bool, optional): Whether to print generation steps.
            Defaults to False.

    Returns:
        str: The generated JSON string for the prompt.
    """
    request_prompt = build_request_prompt(user_request)
    request_token_ids = list(model.encode(request_prompt)[0])
    input_token_ids = base_token_ids + request_token_ids
    generated_text = ""

    while True:
        if generated_text.endswith('}}'):
            break

        allowed_next = tracker.get_allowed_next(
            generated_text, len(user_request)
        )

        if not allowed_next:
            break

        is_forced_literal = (
            len(allowed_next) == 1
            and allowed_next[0] not in DECISION_SENTINELS
        )
        if is_forced_literal:
            forced_text = allowed_next[0]
            forced_token_ids = list(model.encode(forced_text)[0])
            input_token_ids += forced_token_ids
            generated_text += forced_text
            if verbose:
                print(
                    '{"prompt": "' + user_request + '", "name": "'
                    + generated_text
                )
            continue

        logits = model.get_logits_from_input_ids(input_token_ids)

        for token_id in range(len(logits)):
            if token_id not in vocab:
                logits[token_id] = float("-inf")
                continue
            token_str = vocab[token_id]
            if not token_str:
                logits[token_id] = float("-inf")
                continue
            if not token_is_allowed(token_str, allowed_next):
                logits[token_id] = float("-inf")

        best_logit = max(logits)
        if best_logit == float("-inf"):
            break
        best_token_id = logits.index(best_logit)
        best_token_str = vocab[best_token_id]
        generated_text += best_token_str
        input_token_ids.append(best_token_id)
        if verbose:
            print(
                '{"prompt": "' + user_request + '", "name": "' + generated_text
            )

    return generated_text
