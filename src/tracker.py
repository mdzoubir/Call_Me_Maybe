from typing import List
from src.schema import FunctionDefinition

STRING_UNLOCK = ""
NUMBER_START_UNLOCK = "NUM_START"
NUMBER_CONT_UNLOCK = "NUM_CONT"
INTEGER_START_UNLOCK = "INT_START"
INTEGER_CONT_UNLOCK = "INT_CONT"


class JSONTracker:
    """Tracks the generation state and enforces the JSON output grammar."""

    def __init__(self, functions: List[FunctionDefinition]) -> None:
        self._functions_map = {f.name: f for f in functions}

    def get_allowed_next(self, cur_sequence: str) -> List[str]:
        if '"' not in cur_sequence:
            return self._handle_name(cur_sequence)

        function_name, after_closing_quote = cur_sequence.split('"', 1)
        bridge = ', "parameters": {'

        bridge_is_not_done = (
            after_closing_quote != bridge
            and bridge.startswith(after_closing_quote)
        )
        if bridge_is_not_done:
            return [bridge[len(after_closing_quote):]]

        text_inside_params = after_closing_quote[len(bridge):]
        if function_name in self._functions_map:
            return self._handle_parameters(function_name, text_inside_params)

        return []

    def _handle_name(self, typed_so_far: str) -> List[str]:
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
                is_integer = (param_info.type == "integer")
                start_unlock = INTEGER_START_UNLOCK if is_integer else NUMBER_START_UNLOCK
                cont_unlock = INTEGER_CONT_UNLOCK if is_integer else NUMBER_CONT_UNLOCK

                # SAFETY CAP: If the number string is getting suspiciously long, force it to close!
                if len(remaining) > 20:
                    return [separator]

                end_of_number = -1
                for pos, char in enumerate(remaining):
                    if char in ",}":
                        end_of_number = pos
                        break
                if end_of_number == -1:
                    if remaining == "":
                        return [start_unlock]
                    
                    last_char = remaining[-1]
                    if last_char in "-+eE.":
                        return [cont_unlock] 
                    if not is_integer and '.' not in remaining:
                        return [cont_unlock, "."] # Force it to be able to type a decimal point
                    return [cont_unlock, separator]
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
                closing_quote = -1
                escaped = False
                for i in range(1, len(remaining)):
                    if escaped:
                        escaped = False
                    elif remaining[i] == '\\':
                        escaped = True
                    elif remaining[i] == '"':
                        closing_quote = i
                        break
                
                if closing_quote == -1:
                    # MAX LENGTH ENFORCEMENT to prevent infinite repetitions
                    MAX_ARG_LENGTH = 60
                    if len(remaining[1:]) >= MAX_ARG_LENGTH:
                        if is_last:
                            return ['"}', '"} ', '"}}']
                        else:
                            return ['",', '", ']

                    if is_last:
                        return [STRING_UNLOCK, '"', '"}', '"} ', '"}}']
                    else:
                        return [STRING_UNLOCK, '"', '",', '", ']
                        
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