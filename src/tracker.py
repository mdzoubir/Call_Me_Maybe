from typing import List
from src.schema import FunctionDefinition

STRING_UNLOCK = ""
NUMBER_START_UNLOCK = "NUM_START"
NUMBER_CONT_UNLOCK = "NUM_CONT"


class JSONTracker:
    """Tracks the generation state and enforces the JSON output grammar.

    The model must produce a JSON fragment with this exact structure::

        fn_name", "parameters": {"key": value, ...}}

    Attributes:
        _functions_map: Dictionary mapping each function name to its
            ``FunctionDefinition`` schema.
    """

    def __init__(self, functions: List[FunctionDefinition]) -> None:
        """Initialise the tracker with the set of available functions.

        Args:
            functions: List of function definitions
        """
        self._functions_map = {f.name: f for f in functions}

    def get_allowed_next(self, cur_sequence: str) -> List[str]:
        """Return the list of things the model is allowed to type next.

        Args:
            cur_sequence: The full string the model has generated

        Returns:
            A list of allowed next strings.
        """

        if '"' not in cur_sequence:
            return self._handle_name(cur_sequence)

        function_name, after_closing_quote = cur_sequence.split('"', 1)

        bridge = ', "parameters": {'

        bridge_is_not_done = (
            after_closing_quote != bridge
            and bridge.startswith(after_closing_quote)
        )
        if bridge_is_not_done:
            still_needed = bridge[len(after_closing_quote):]
            return [still_needed]

        text_inside_params = after_closing_quote[len(bridge):]
        if function_name in self._functions_map:
            return self._handle_parameters(function_name, text_inside_params)

        return []

    def _handle_name(self, typed_so_far: str) -> List[str]:
        """Return what is still needed to complete a valid function name.

        Args:
            typed_so_far: Characters the model has generated so far
                for the function name (before the closing quote).

        Returns:
            A list of string suffixes the model must type next.
        """
        valid_next: List[str] = []
        for fn_name in self._functions_map:
            if fn_name.startswith(typed_so_far):
                remaining_name = fn_name[len(typed_so_far):]
                if remaining_name:
                    valid_next.append(remaining_name)
                else:
                    valid_next.append('"')
        return valid_next

    def _handle_parameters(
        self, function_name: str, typed_inside_params: str
    ) -> List[str]:
        """Return what is allowed next inside the parameters block.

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
            separator = "}" if is_last else ", "

            expected_key = f'"{param_name}": '
            if not remaining.startswith(expected_key):
                if expected_key.startswith(remaining):
                    return [expected_key[len(remaining):]]
                return []

            remaining = remaining[len(expected_key):]
            if param_info.type in ("number", "integer", "float"):
                end_of_number = -1
                for pos, char in enumerate(remaining):
                    if char in ",}":
                        end_of_number = pos
                        break
                if end_of_number == -1:
                    if remaining == "":
                        return [NUMBER_START_UNLOCK]
                    return [NUMBER_CONT_UNLOCK, separator]
                remaining = remaining[end_of_number:]

            elif param_info.type == "boolean":
                if remaining.startswith("true"):
                    remaining = remaining[len("true"):]
                elif remaining.startswith("false"):
                    remaining = remaining[len("false"):]
                else:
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
                    # WE ARE INSIDE THE STRING
                    # Unlock the string contents, but also explicitly allow the model 
                    # to use multi-character closing tokens to prevent infinite loops.
                    if is_last:
                        return [STRING_UNLOCK, '"}', '"} ', '"}}']
                    else:
                        return [STRING_UNLOCK, '",', '", ']
                        
                remaining = remaining[closing_quote + 1:]

            if not remaining.startswith(separator):
                if separator.startswith(remaining):
                    return [separator[len(remaining):]]
                return []
            remaining = remaining[len(separator):]

        expected_close = "}}" if not param_list else "}"

        if remaining == expected_close:
            return []
        if expected_close.startswith(remaining):
            return [expected_close[len(remaining):]]
        return []
