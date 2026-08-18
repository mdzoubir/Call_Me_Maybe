import sys
import os
import json
import argparse
from typing import Dict, List
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from src.tracker import *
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
    for allowed in allowed_next:

        if allowed == STRING_UNLOCK:
            if (
                '”' not in token_string 
                and '“' not in token_string 
                and not any(ord(c) < 32 for c in token_string)
            ):
                if '"' not in token_string.replace('\\"', ''):
                    return True

        elif allowed == '"':
            if token_string == '"':
                return True

        elif allowed == NUMBER_START_UNLOCK:
            if token_string and all(c in VALID_NUM_START for c in token_string):
                return True

        elif allowed == NUMBER_CONT_UNLOCK:
            if token_string and all(c in VALID_NUM_CONT for c in token_string):
                return True

        elif allowed == INTEGER_START_UNLOCK:
            if token_string and all(c in VALID_INT_START for c in token_string):
                return True

        elif allowed == INTEGER_CONT_UNLOCK:
            if token_string and all(c in VALID_INT_CONT for c in token_string):
                return True

        else:
            if allowed.startswith(token_string):
                return True

    return False

# def build_base_prompt(functions: List[FunctionDefinition]) -> str:
#     """Build the static part of the prompt fed to the language model."""
#     function_lines = []
#     for fn in functions:
#         params = ", ".join(
#             f'"{name}": {info.type}'
#             for name, info in fn.parameters.items()
#         )
#         function_lines.append(f"- {fn.name}({params})")

#     prompt = (
#         "System: Convert the User Request into a strict JSON function call.\n"
#         "Rule:\n"
#         "1. 'number' types must be floats (e.g. 3.0).\n\n"
#         "Functions:\n" + "\n".join(function_lines) + "\n\n"
#         "Examples:\n"
#         '{"prompt": "Replace all numbers in \'A 1\' with NUMBERS", "name": "fn_substitute_string_with_regex", "parameters": {"source_string": "A 1", "regex": "\\\\d+", "replacement": "NUMBERS"}}\n'
#         '{"prompt": "Replace all vowels in \'Cat\' with asterisks", "name": "fn_substitute_string_with_regex", "parameters": {"source_string": "Cat", "regex": "[aeiouAEIOU]", "replacement": "*"}}\n\n'
#     )
#     return prompt

def build_base_prompt(functions: List[FunctionDefinition]) -> str:
    """Build the static part of the prompt fed to the language model."""
    prompt = (
        "You need to respond in valid json format using the functions provided.\n"
        "Keep string values short and concise. Do not repeat patterns.\n\n" +
        " ".join([f.name for f in functions])
    )
    return prompt

# def build_base_prompt(functions: List[FunctionDefinition]) -> str:
#     """Build the static part of the prompt fed to the language model."""
#     function_lines = []
#     for fn in functions:
#         params = ", ".join(
#             f'"{name}": {info.type}'
#             for name, info in fn.parameters.items()
#         )
#         function_lines.append(f"- {fn.name}({params})")

#     prompt = (
#         "System: Convert the User Request into a strict JSON function call.\n"
#         "Rules:\n"
#         "1. 'number' types must be floats (e.g. 3.0).\n"
#         "2. Extract string values EXACTLY from the request.\n"
#         "3. The regex to match numbers MUST be exactly: \\\\d+\n"
#         "4. The regex to match vowels MUST be exactly: [aeiouAEIOU]\n"
#         "5. The replacement for asterisks MUST be exactly: *\n\n"
#         "Functions:\n" + "\n".join(function_lines) + "\n\n"
#     )
#     return prompt



def build_request_prompt(user_request: str) -> str:
    """Build the user-specific suffix of the prompt."""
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
    """Run the constrained decoding loop for a single user request."""
    request_prompt = build_request_prompt(user_request)
    request_token_ids = (model.encode(request_prompt)[0]).tolist()
    input_token_ids = base_token_ids + request_token_ids
    generated_text = ""

    MAX_TOKENS = len(request_token_ids) + 200
    token_count = 0

    while True:
        token_count += 1
        if token_count > MAX_TOKENS:
            break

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

        best_token_id = logits.index(max(logits))
        best_token_str = vocab[best_token_id]
        generated_text += best_token_str
        input_token_ids.append(best_token_id)
        if verbose:
            print('{"prompt": "' + user_request + '", "name": "' + generated_text)

    return generated_text


def main() -> None:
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

        try:
            parsed_object = json.loads(raw_candidate)
        except json.JSONDecodeError:
            parsed_object = {"prompt": prompt_entry.prompt, "name": "error", "parameters": {}}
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