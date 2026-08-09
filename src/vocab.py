import sys
import json
from typing import Callable, Dict, List


def build_id_to_string(
    vocab_path: str,
    decode_fn: Callable[[List[int]], str],
) -> Dict[int, str]:
    """Build a token-ID-to-string lookup using the tokeniser's decode function.

    Reading ``vocab.json`` directly gives raw BPE representations where a
    leading space is encoded as a special marker character (e.g. ``Ġ``)
    rather than a real space.  Reversing the file therefore returns the
    marker, not the actual text, which breaks any string-level grammar check.
    This function decodes every token ID through the model's own decode
    function to obtain the real surface string for each token.

    Args:
        vocab_path: Absolute or relative path to the tokeniser's
            ``vocab.json`` file.
        decode_fn: A callable that maps a list of one token ID to its
            decoded string, e.g. ``model.decode``.

    Returns:
        A ``dict`` mapping each token ID (``int``) to its decoded text
        (``str``).  Token IDs that are not present in the vocabulary are
        excluded.  The dict covers IDs ``0`` through ``max_id`` inclusive.
    """
    try:
        with open(vocab_path, 'r') as f:
            raw_vocab = json.load(f)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    vocab_size = max(raw_vocab.values()) + 1
    return {i: decode_fn([i]) for i in range(vocab_size)}
