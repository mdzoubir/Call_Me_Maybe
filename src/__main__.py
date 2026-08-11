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

# Maximum number of tokens the model can generate for one prompt.
# This prevents infinite loops if the grammar ever gets stuck.
MAX_STEPS = 300

# Characters valid at the VERY START of a number (sign is allowed here).
# We include ' ' because BPE tokens often start with a space (e.g. " -").
VALID_NUM_START = set(" 0123456789.-+")
# Characters valid INSIDE a number after the first digit (no sign).
VALID_NUM_CONT = set(" 0123456789.")


# Validation logic for allowed tokens

def token_is_allowed(
    token_string: str,
    allowed_next: List[str],
) -> bool:
    """Decide whether a vocabulary token is legal at the current step.

    The tracker returns a list of *allowed* entries.  Each entry is one
    of three kinds:

    - ``STRING_UNLOCK`` (empty string ``""``): we are inside a JSON
      string value.  Any token is allowed *except* one that contains a
      bare quote or backslash, which would corrupt the string.  A lone
      closing-quote token is always allowed.
    - ``NUMBER_START_UNLOCK``: at the start of a number value.  The
      token is legal if every one of its characters is a digit, sign
      (``+``/``-``), or dot.  This lets a merged BPE token like
      ``"-265"`` pass in a single step instead of being blocked.
    - ``NUMBER_CONT_UNLOCK``: inside a number after the first digit.
      Same as above but the sign is no longer accepted.
    - Any other string: a literal chunk the model must produce next.
      The token is legal if the required chunk *starts with* the token
      text (a single BPE token may cover several characters at once).

    Args:
        token_string: The decoded text of the candidate vocabulary token.
        allowed_next: The list returned by ``JSONTracker.get_allowed_next``
            for the current generation step.

    Returns:
        ``True`` if the token is allowed at this step, ``False`` otherwise.
    """
    for allowed in allowed_next:

        if allowed == STRING_UNLOCK:
            # Inside a string: a lone quote closes the string.
            if token_string == '"':
                return True
            # Any other token is fine as long as it has no quote/backslash.
            if '"' not in token_string and '\\' not in token_string:
                return True

        elif allowed == NUMBER_START_UNLOCK:
            # At the start of a number: allow any token whose every
            # character is a digit, sign (+/-), or dot.
            # This lets a BPE token like "-265" pass in a single step.
            if token_string and all(
                c in VALID_NUM_START for c in token_string
            ):
                return True

        elif allowed == NUMBER_CONT_UNLOCK:
            # Inside a number (sign already used): digits and dot only.
            if token_string and all(
                c in VALID_NUM_CONT for c in token_string
            ):
                return True

        else:
            # Literal chunk: legal if `allowed` starts with `token_string`.
            if allowed.startswith(token_string):
                return True

    return False


# Prompt builder
def build_prompt(
    user_request: str, functions: List[FunctionDefinition]
) -> str:
    """Build the minimal prompt fed to the language model.
    Contains only what constrained decoding cannot supply itself:
    the set of callable function signatures (name + parameter types)
    and the user's natural-language request.  The JSON prefix at the
    end anchors the tracker to Phase 1 (function-name selection).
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
        f"Functions:\n" + "\n".join(function_lines) + "\n\n"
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

    At every generation step the loop:

    1. Asks the model for raw probability scores (logits) over the full
       vocabulary.
    2. Asks the tracker which tokens are grammatically allowed next.
    3. Sets every disallowed token's score to ``-inf`` (masking).
    4. Picks the highest-scoring remaining token (greedy decoding).
    5. Appends it to ``generated_text`` and repeats.

    Generation stops when the tracker returns an empty list, signalling
    that a complete, valid JSON fragment has been produced.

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
        success, e.g. ``fn_add", "parameters": {"a": 2.0, "b": 3.0}}``.
        Returns ``None`` if generation failed (dead grammar state or
        step budget exceeded); the error is printed to ``stderr``.
    """
    full_prompt = build_prompt(user_request, functions)

    input_token_ids = (model.encode(full_prompt)[0]).tolist()

    # `generated_text` grows as the model generates tokens.
    # It only holds the part AFTER '"name": "', for example:
    #   fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
    generated_text = ""

    for _ in range(MAX_STEPS):
        # Step 1: get the model's raw scores for every possible next token.
        logits = model.get_logits_from_input_ids(input_token_ids)
        # Step 2: ask the tracker what is allowed at this point.
        allowed_next = tracker.get_allowed_next(generated_text)
        print("----get allowed next ", tracker.get_allowed_next(generated_text))
        print("----allowed next ", allowed_next)

        # An empty allowed list means the JSON object is complete.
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

        # Step 4: pick the highest-scoring allowed token.
        best_token_id = logits.index(max(logits))

        if logits[best_token_id] == float("-inf"):
            # Every token was masked — something went wrong.
            print(
                f"[ERROR] Prompt {prompt_index}: no legal token found. "
                f"Skipping.",
                file=sys.stderr,
            )
            return None

        # Step 5: append the chosen token and feed it back to the model.
        best_token_str = vocab[best_token_id]
        generated_text += best_token_str
        input_token_ids.append(best_token_id)

    else:
        # Loop finished without a break = we hit the step limit.
        print(
            f"[ERROR] Prompt {prompt_index}: hit the {MAX_STEPS}-step limit. "
            f"Skipping.",
            file=sys.stderr,
        )
        return None

    return generated_text


def main() -> None:
    """Entry point: parse CLI arguments, run generation, write output.

    Loads the function definitions and test prompts from disk, sets up
    the model, vocabulary, and grammar tracker, then runs the constrained
    decoding loop for every prompt.  Valid results are written as a JSON
    array to the output file specified by ``--output``.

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
    args = parser.parse_args()

    prompts = load_function_calling_tests(args.input)
    functions = load_functions_definition(args.functions_definition)

    # Set up the model and vocabulary lookup table
    model = Small_LLM_Model()
    vocab = build_id_to_string(model.get_path_to_vocab_file(), model.decode)

    # Create the grammar tracker
    tracker = JSONTracker(functions)

    # Process each prompt and collect results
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
            continue  # error already printed; skip this prompt

        # Reconstruct the full JSON object.
        # We use json.dumps for the prompt text so special characters
        # (quotes, backslashes) in the user's request are safely escaped.
        raw_candidate = (
            '{"prompt": ' + json.dumps(prompt_entry.prompt)
            + ', "name": "' + generated_fragment
        )

        # Validate: must be parseable JSON.
        try:
            parsed_object = json.loads(raw_candidate)
        except json.JSONDecodeError as error:
            print(
                f"[ERROR] Prompt {index} produced invalid JSON: {error}",
                file=sys.stderr,
            )
            continue

        # Validate: must have exactly the three required keys.
        if set(parsed_object.keys()) != {"prompt", "name", "parameters"}:
            print(
                f"[ERROR] Prompt {index} has wrong keys: "
                f"{list(parsed_object.keys())}",
                file=sys.stderr,
            )
            continue

        results.append(json.dumps(parsed_object))

    # Write all results to the output file
    output_content = "[\n" + ",\n".join(results) + "\n]"

    try:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as output_file:
            output_file.write(output_content)
        print(f"Successfully wrote results to {args.output}")
    except Exception as error:
        print(f"Error writing output file: {error}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error {error}", file=sys.stderr)
