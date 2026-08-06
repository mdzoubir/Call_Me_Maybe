import sys
import argparse
from llm_sdk import Small_LLM_Model
from src.decoder import mask_logits
from src.fsm import JSONTracker
from src.vocab import build_id_to_string # type: ignore[attr-defined]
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

    current_sequence = ""
    generated_ids: list[int] = []
    tracker = JSONTracker(load_functions_definition(args.functions_definition))
    print("[+] Building token lookup table (one-time)...")
    vocab = build_id_to_string(model.get_path_to_vocab_file(), model.decode)
    print(f"[+] Loaded {len(vocab)} tokens")
    for _ in range(30):
        logits = model.get_logits_from_input_ids(token_ids + generated_ids)
        masked = mask_logits(logits, vocab, tracker, current_sequence)

        if max(masked) == float("-inf"):
            print(f"[STOPPED] No valid tokens left. Sequence so far: {current_sequence!r}")
            break

        next_id = masked.index(max(masked))
        next_str = vocab[next_id]

        current_sequence += next_str
        generated_ids.append(next_id)
        print(repr(current_sequence))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error {e}", file=sys.stderr)
        sys.exit(1)
