"""Main entry point for the constrained decoding engine.

This module parses command-line arguments, loads definitions and tests,
and coordinates the generation loop using a small language model.
"""
import sys
import os
import json
import argparse
from typing import Dict, List
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from src.tracker import (
    JSONTracker, STRING_UNLOCK, NUMBER_START_UNLOCK, NUMBER_CONT_UNLOCK,
    INTEGER_START_UNLOCK, INTEGER_CONT_UNLOCK
)
from src.vocab import build_id_to_string
from src.schema import (
    FunctionDefinition, load_functions_definition, load_function_calling_tests
)

VALID_NUM_START = set("0123456789.-+")
VALID_NUM_CONT = set("0123456789.")
VALID_INT_START = set("0123456789-+")
VALID_INT_CONT = set("0123456789")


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
            if (
                " *" in token_string
                or "**" in token_string
            ):
                continue

            if (
                '”' not in token_string
                and '“' not in token_string
            ):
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
                for other in allowed_next:
                    if (
                        other == STRING_UNLOCK
                        or other.startswith("NUM_")
                        or other.startswith("INT_")
                    ):
                        continue
                    if other == '"' and suffix == '"':
                        return True
                    if other.startswith(suffix):
                        return True

        elif allowed == '"':
            if token_string == '"':
                return True

        elif allowed == NUMBER_START_UNLOCK:
            if token_string and all(
                c in VALID_NUM_START for c in token_string
            ):
                return True

        elif allowed == NUMBER_CONT_UNLOCK:
            if token_string and all(c in VALID_NUM_CONT for c in token_string):
                return True

        elif allowed == INTEGER_START_UNLOCK:
            if token_string and all(
                c in VALID_INT_START for c in token_string
            ):
                return True

        elif allowed == INTEGER_CONT_UNLOCK:
            if token_string and all(c in VALID_INT_CONT for c in token_string):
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
        [f.name + f.description for f in functions]
    )
    prompt = (
        "System: Select the appropriate function for every prompt with the "
        "correct argument values.\n\n"
        f"Functions: {formatted_functions}"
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
    request_token_ids = (model.encode(request_prompt)[0]).tolist()
    input_token_ids = base_token_ids + request_token_ids
    generated_text = ""

    while True:
        logits = model.get_logits_from_input_ids(input_token_ids)
        allowed_next = tracker.get_allowed_next(generated_text)

        if generated_text.endswith('}}'):
            break

        if not allowed_next:
            break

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
            break  # No valid token found, stop generation
        best_token_id = logits.index(best_logit)
        best_token_str = vocab[best_token_id]
        generated_text += best_token_str
        input_token_ids.append(best_token_id)
        if verbose:
            print(
                '{"prompt": "' + user_request + '", "name": "' + generated_text
            )

    return generated_text


def main() -> None:
    """Main execution function to run the constrained decoding engine.

    Parses command-line arguments, loads the model and data, and executes
    the constrained generation over all test prompts, writing the results
    to an output JSON file.
    """
    parser = argparse.ArgumentParser(
        description="Constrained Decoding Engine for Function Calling"
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print each step of the generation process",
    )
    args = parser.parse_args()

    prompts = load_function_calling_tests(args.input)
    functions = load_functions_definition(args.functions_definition)

    model = Small_LLM_Model(model_name=args.model)
    vocab = build_id_to_string(model.get_path_to_vocab_file(), model.decode)

    tracker = JSONTracker(functions)

    base_prompt = build_base_prompt(functions)
    base_token_ids = (model.encode(base_prompt)[0]).tolist()

    results: List[str] = []

    for index, prompt_entry in enumerate(prompts):
        generated_fragment = generate_json_for_prompt(
            model=model,
            vocab=vocab,
            tracker=tracker,
            user_request=prompt_entry.prompt,
            base_token_ids=base_token_ids,
            verbose=args.verbose,
        )

        raw_candidate = (
            '{"prompt": ' + json.dumps(prompt_entry.prompt)
            + ', "name": "' + generated_fragment
        )

        results.append(raw_candidate)

    output_content = "[\n" + ",\n".join(results) + "\n]"
    try:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as output_file:
            output_file.write(output_content)
    except Exception as error:
        print(f"Error writing output file: {error}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error {error}", file=sys.stderr)
