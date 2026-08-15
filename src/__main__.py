import sys
import os
import json
import argparse
from typing import Dict, List
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from src.tracker import (
    JSONTracker, STRING_UNLOCK, NUMBER_START_UNLOCK, NUMBER_CONT_UNLOCK
)
from src.vocab import build_id_to_string
from src.schema import (
    FunctionDefinition, load_functions_definition, load_function_calling_tests
)

MAX_STEPS = 300
VALID_NUM_START = set(" 0123456789.-+")
VALID_NUM_CONT = set(" 0123456789.")


def token_is_allowed(
    token_string: str,
    allowed_next: List[str],
) -> bool:
    """Decide whether a vocabulary token is legal at the current step.

    Args:
        token_string: The decoded text of the candidate vocabulary token.
        allowed_next: The list returned by ``JSONTracker.get_allowed_next``

    Returns:
        ``True`` if the token is allowed at this step, ``False`` otherwise.
    """
    for allowed in allowed_next:

        if allowed == STRING_UNLOCK:
            if token_string == '"':
                return True
            if '"' not in token_string and '\\' not in token_string:
                return True

        elif allowed == NUMBER_START_UNLOCK:
            if token_string and all(
                c in VALID_NUM_START for c in token_string
            ):
                return True

        elif allowed == NUMBER_CONT_UNLOCK:
            if token_string and all(
                c in VALID_NUM_CONT for c in token_string
            ):
                return True

        else:
            if allowed.startswith(token_string):
                return True

    return False


def build_prompt(
    user_request: str, functions: List[FunctionDefinition]
) -> str:
    """Build the minimal prompt fed to the language model.

    Args:
        user_request: The natural-language instruction from the user.
        functions: Available function definitions.

    Returns:
        The complete prompt string ready to be tokenised.
    """
    function_lines = []
    for fn in functions:
        params = ", ".join(
            f'{name}: {info.type}'
            for name, info in fn.parameters.items()
        )
        function_lines.append(f"- {fn.name}({params})")
    prompt = (
        "Functions:\n" + "\n".join(function_lines) + "\n\n"
        f"Task: {user_request}\n"
        f'[{{"prompt": "{user_request}", "name": "'
    )
    return prompt


def generate_json_for_prompt(
    model: Small_LLM_Model,
    vocab: Dict[int, str],
    tracker: JSONTracker,
    user_request: str,
    functions: List[FunctionDefinition],
    prompt_index: int,
) -> str | None:
    """Run the constrained decoding loop for a single user request.

    Args:
        model: The language model used for logit prediction and encoding.
        vocab: A dictionary mapping token IDs to their decoded strings,
            as built by ``build_id_to_string``.
        tracker: The ``JSONTracker`` instance that enforces the grammar.
        user_request: The natural-language instruction for this prompt.
        functions: Available function definitions, passed to
            ``build_prompt`` to construct the model input.
        prompt_index: Zero-based index of this prompt in the test file,
            used only for error messages.

    Returns:
        The generated JSON fragment (the part after ``"name": "``) on
        success.
        Returns ``None`` if generation failed (dead grammar state or
        step budget exceeded); the error is printed to ``stderr``.
    """
    full_prompt = build_prompt(user_request, functions)
    input_token_ids = (model.encode(full_prompt)[0]).tolist()
    generated_text = ""

    for _ in range(MAX_STEPS):
        logits = model.get_logits_from_input_ids(input_token_ids)
        allowed_next = tracker.get_allowed_next(generated_text)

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

        best_token_id = logits.index(max(logits))

        best_token_str = vocab[best_token_id]
        generated_text += best_token_str
        input_token_ids.append(best_token_id)
        print('{{"prompt": "' + user_request + '", "name": "' + generated_text)
    else:
        print(
            f"[ERROR] Prompt {prompt_index}: hit the {MAX_STEPS}-step limit. "
            f"Skipping.",
            file=sys.stderr,
        )
        return None

    return generated_text


def main() -> None:
    """Entry point: parse CLI arguments, run generation, write output.

    CLI arguments:
        --functions_definition: Path to the JSON file that defines the
            available functions (default:
            ``data/input/functions_definition.json``).
        --input: Path to the JSON file containing test prompts (default:
            ``data/input/function_calling_tests.json``).
        --output / -output: Path for the output JSON file (default:
            ``data/output/function_calling_results.json``).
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
    args = parser.parse_args()

    prompts = load_function_calling_tests(args.input)
    functions = load_functions_definition(args.functions_definition)

    model = Small_LLM_Model(model_name=args.model)
    vocab = build_id_to_string(model.get_path_to_vocab_file(), model.decode)

    tracker = JSONTracker(functions)

    results: List[str] = []

    for index, prompt_entry in enumerate(prompts):
        generated_fragment = generate_json_for_prompt(
            model=model,
            vocab=vocab,
            tracker=tracker,
            user_request=prompt_entry.prompt,
            functions=functions,
            prompt_index=index,
        )

        if generated_fragment is None:
            continue

        raw_candidate = (
            '{"prompt": ' + json.dumps(prompt_entry.prompt)
            + ', "name": "' + generated_fragment
        )
        try:
            parsed_object = json.loads(raw_candidate)
        except json.JSONDecodeError as error:
            print(
                f"[ERROR] Prompt {index} produced invalid JSON: {error}",
                file=sys.stderr,
            )
            continue
        results.append(json.dumps(parsed_object))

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
