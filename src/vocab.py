import sys
import json
from typing import Callable, Dict, List


def build_id_to_string(
    vocab_path: str,
    decode_fn: Callable[[List[int]], str],
) -> Dict[int, str]:
    """
    Build an id-to-token-string lookup using the tokenizer's real decode
    function, not the raw vocab.json keys.

    vocab.json stores tokens in raw BPE form, where a leading space is
    represented by a marker character (commonly 'Ġ') instead of an
    actual space. Reversing vocab.json directly returns that marker, not
    the real text — which breaks any string-level grammar check.
    """
    try:
        with open(vocab_path, 'r') as f:
            raw_vocab = json.load(f)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    vocab_size = max(raw_vocab.values()) + 1
    return {i: decode_fn([i]) for i in range(vocab_size)}
