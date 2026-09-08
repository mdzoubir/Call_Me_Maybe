"""Main entry point for the constrained decoding engine.

This module parses command-line arguments, loads definitions and tests,
and coordinates the generation loop using a small language model.
"""
import sys
import os
import json
import argparse
from typing import List
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from src.tracker import JSONTracker
from src.vocab import build_id_to_string
from src.decoder import build_base_prompt, generate_json_for_prompt
from src.schema import load_functions_definition, load_function_calling_tests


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
    base_token_ids = list(model.encode(base_prompt)[0])

    results: List[str] = []

    for prompt_entry in prompts:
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
