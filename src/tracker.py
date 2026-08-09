from typing import List
from src.schema import FunctionDefinition

# A special sentinel: when the tracker returns this inside a list, it means
# "we are inside a JSON string value — allow any token EXCEPT a bare quote
# or backslash (those would corrupt the string)".
# We use an empty string because no real vocab token ever decodes to "".
STRING_UNLOCK = ""

# These two sentinels are returned when we are inside a number value.
# NUMBER_START_UNLOCK: allow any token where every character is a digit,
#   dot, or sign (+/-). Used at the very start of a number.
# NUMBER_CONT_UNLOCK: same but without sign — once we have already typed
#   at least one digit, a sign can no longer appear.
# Using a whole token at once (e.g. the BPE token "-265") lets the model
# generate negative numbers correctly in a single step.
NUMBER_START_UNLOCK = "NUM_START"
NUMBER_CONT_UNLOCK = "NUM_CONT"


class JSONTracker:
    """Tracks the generation state and enforces the JSON output grammar.

    The model must produce a JSON fragment with this exact structure::

        fn_name", "parameters": {"key": value, ...}}

    This class acts as a state machine.  At each step it examines what
    the model has typed so far and returns the only things it is allowed
    to type next.  Generation is split into three sequential phases:

    - Phase 1: type the function name.
    - Phase 2: type the fixed bridge string ``, "parameters": {``.
    - Phase 3: type each parameter key and value one by one.

    Attributes:
        _functions_map: Dictionary mapping each function name to its
            ``FunctionDefinition`` schema.
    """

    def __init__(self, functions: List[FunctionDefinition]) -> None:
        """Initialise the tracker with the set of available functions.

        Args:
            functions: List of function definitions the model is allowed
                to call.  Each definition contains the function name,
                description, and parameter schema.
        """
        # Build a lookup: function name → function schema
        self._functions_map = {f.name: f for f in functions}

    def get_allowed_next(self, cur_sequence: str) -> List[str]:
        """Return the list of things the model is allowed to type next.

        Examines ``cur_sequence`` (everything generated so far) and
        routes to the correct phase handler.  An empty return list is
        the stop signal: the JSON object is complete.

        The JSON fragment the model must produce has three phases:

        - Phase 1 — function name,   e.g. ``fn_add_numbers``
        - Phase 2 — bridge string,   e.g. ``", "parameters": {``
        - Phase 3 — parameters,      e.g. ``"a": 2, "b": 3}``

        Args:
            cur_sequence: The full string the model has generated so far
                for this prompt (everything after ``"name": "``).

        Returns:
            A list of allowed next strings.  Each entry is either a
            literal chunk the model must produce, or one of the module-
            level sentinel strings (``STRING_UNLOCK``,
            ``NUMBER_START_UNLOCK``, ``NUMBER_CONT_UNLOCK``) that tell
            the masking loop to accept a whole class of tokens.
            An empty list means generation is complete.
        """

        # Phase 1: function name (no closing quote yet)
        if '"' not in cur_sequence:
            return self._handle_name(cur_sequence)

        # Split at the first closing quote to get name and what came after
        function_name, after_closing_quote = cur_sequence.split('"', 1)

        bridge = ', "parameters": {'

        # Phase 2: the fixed bridge string
        bridge_is_not_done = (
            after_closing_quote != bridge
            and bridge.startswith(after_closing_quote)
        )
        if bridge_is_not_done:
            still_needed = bridge[len(after_closing_quote):]
            return [still_needed]

        # Phase 3: the parameters
        text_inside_params = after_closing_quote[len(bridge):]
        if function_name in self._functions_map:
            return self._handle_parameters(function_name, text_inside_params)

        return []

    # -------------------------------------------------------------------- #
    #  Phase 1: pick the function name                                      #
    # -------------------------------------------------------------------- #

    def _handle_name(self, typed_so_far: str) -> List[str]:
        """Return what is still needed to complete a valid function name.

        Compares ``typed_so_far`` against every known function name and
        returns the suffix still required.  If the name is already
        complete, returns ``['"']`` to close it.

        Args:
            typed_so_far: Characters the model has generated so far
                for the function name (before the closing quote).

        Returns:
            A list of string suffixes the model must type next.  For
            example, if ``typed_so_far`` is ``"fn_add"`` and only
            ``"fn_add_numbers"`` matches, returns ``["_numbers"]``.
            Returns ``['"']`` when a name is fully typed.
        """
        valid_next: List[str] = []
        for fn_name in self._functions_map:
            if fn_name.startswith(typed_so_far):
                remaining_name = fn_name[len(typed_so_far):]
                if remaining_name:
                    valid_next.append(remaining_name)  # still characters left
                else:
                    valid_next.append('"')             # name done, close it
        return valid_next

    # -------------------------------------------------------------------- #
    #  Phase 3: type each parameter key and value                           #
    # -------------------------------------------------------------------- #

    def _handle_parameters(
        self, function_name: str, typed_inside_params: str
    ) -> List[str]:
        """Return what is allowed next inside the parameters block.

        Walks through the parameter list of ``function_name`` from left
        to right, consuming ``typed_inside_params`` as it recognises
        each key and value.  When a value is incomplete it returns the
        appropriate sentinel or literal suffix.

        Args:
            function_name: Name of the function whose schema is used to
                validate the parameters.
            typed_inside_params: The portion of the generated text that
                comes after the bridge string ``", "parameters": {``.

        Returns:
            A list of allowed next strings (same contract as
            ``get_allowed_next``).  Returns ``[]`` when all parameters
            and the final closing brace have been consumed.
        """
        func_schema = self._functions_map[function_name]
        param_list = list(func_schema.parameters.items())
        remaining = typed_inside_params

        for index, (param_name, param_info) in enumerate(param_list):
            is_last = (index == len(param_list) - 1)
            # Separator after each value: "}" for last, "," for others.
            # We omit spaces so the model can output BPE tokens with leading
            # spaces (like " -265") naturally.
            separator = "}" if is_last else ","

            # 1. Force the key, e.g. "a":
            expected_key = f'"{param_name}":'
            if not remaining.startswith(expected_key):
                # Key is not fully typed yet — force the remaining part of it
                if expected_key.startswith(remaining):
                    return [expected_key[len(remaining):]]
                return []
            # Key is recognised — chop it off and move to the value
            remaining = remaining[len(expected_key):]

            # 2. Consume the value

            if param_info.type == "number":
                # Find where the number ends (at the separator character)
                end_of_number = -1
                for pos, char in enumerate(remaining):
                    if char in ",}":
                        end_of_number = pos
                        break
                if end_of_number == -1:
                    # Number is not finished yet.
                    # Return a sentinel so the masking loop in __main__.py
                    # will accept any whole token made of digit characters
                    # (e.g. the BPE token "-265" passes in one step).
                    if remaining == "":
                        # First character — sign is still allowed.
                        return [NUMBER_START_UNLOCK, separator[0]]
                    # At least one digit typed — sign no longer allowed.
                    return [NUMBER_CONT_UNLOCK, separator[0]]
                remaining = remaining[end_of_number:]

            elif param_info.type == "boolean":
                if remaining.startswith("true"):
                    remaining = remaining[len("true"):]
                elif remaining.startswith("false"):
                    remaining = remaining[len("false"):]
                else:
                    # Partially typed — return what is still needed
                    options: List[str] = []
                    if "true".startswith(remaining):
                        options.append("true"[len(remaining):])
                    if "false".startswith(remaining):
                        options.append("false"[len(remaining):])
                    return options

            elif param_info.type == "string":
                if not remaining.startswith('"'):
                    return ['"']
                closing_quote = remaining.find('"', 1)
                if closing_quote == -1:
                    # Still inside the string — unlock the vocabulary
                    if len(remaining) > 100:  # safety cap against runaway
                        return ['"']
                    return [STRING_UNLOCK]
                remaining = remaining[closing_quote + 1:]

            # 3. Force the separator ("," or "}") after the value
            # This ensures we transition correctly to the next key or
            # finalize the JSON object.
            if not remaining.startswith(separator):
                if separator.startswith(remaining):
                    return [separator[len(remaining):]]
                return []
            remaining = remaining[len(separator):]

        # All parameters done: close the outer JSON object with "}"
        outer_close = "}"
        if remaining == outer_close:
            return []  # Perfectly finished — tell the caller to stop
        if outer_close.startswith(remaining):
            return [outer_close[len(remaining):]]
        return []
