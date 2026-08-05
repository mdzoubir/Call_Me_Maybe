import sys
import argparse
from llm_sdk import Small_LLM_Model
from .schema import load_functions_definition


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Constrained Decoding Engine for Function Calling"
    )
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calling_results.json"
    )
    args = parser.parse_args()

    print(f"Functions Path: {args.functions_definition}")
    print(f"Input Path:     {args.input}")
    print(f"Output Path:    {args.output}")

    print("\n[+] Initializing Small_LLM_Model...")
    model = Small_LLM_Model()

    sample_text = "what is the remainder of dividing 10 by 3"
    token_ids = model.encode(sample_text)[0].tolist()
    MAX_TOKENS = 0

    for _ in range(MAX_TOKENS):
        logits = model.get_logits_from_input_ids(token_ids)
        next_token_id = logits.index(max(logits))
        token_ids.append(next_token_id)
        sample_text += model.decode([next_token_id])
        print(sample_text)
    print(load_functions_definition(args.functions_definition))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error {e}", file=sys.stderr)
        sys.exit(1)
