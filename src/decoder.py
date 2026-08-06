from typing import List, Dict

from src.fsm import JSONTracker


def mask_logits(
    logits: List[float],
    id_to_string: Dict[int, str],
    tracker: JSONTracker,
    current_sequence: str,
) -> List[float]:
    """
    Mask every logit whose token would break grammar validity.

    For each candidate token id, decode its string form and check whether
    appending it to current_sequence is still a valid (possibly
    incomplete) sequence according to the grammar tracker. Unknown or
    invalid tokens are masked to -inf.
    """
    masked = list(logits)
    for token_id in range(len(masked)):
        token_str = id_to_string.get(token_id)
        if token_str is None:
            masked[token_id] = float("-inf")  # unknown id — safest to reject
            continue
        candidate = current_sequence + token_str
        if not tracker.get_allowed_next(candidate):  # [] means invalid
            masked[token_id] = float("-inf")
    return masked
