"""JSON generation tracker and logit masking rules.

This module provides the JSONTracker class, which enforces JSON structural
grammar and schema-aware type constraints during text generation.
"""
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
        """Initialize the JSONTracker with a list of function definitions.

        Args:
            functions (List[FunctionDefinition]): A list of functions defining
                the allowed schema.
        """
        self._functions_map = {f.name: f for f in functions}

    def get_allowed_next(
        self, cur_sequence: str, prompt_len: int
    ) -> List[str]:
        """Determine the allowed next strings given the currently generated
        sequence.

        Args:
            cur_sequence (str): The JSON sequence generated so far.
            prompt_len (int): Len of the prompt

        Returns:
            List[str]: A list of allowed next strings or special unlock tokens.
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
            return [bridge[len(after_closing_quote):]]

        text_inside_params = after_closing_quote[len(bridge):]
        if function_name in self._functions_map:
            return self._handle_parameters(
                function_name, text_inside_params, prompt_len
            )

        return []

    def _handle_name(self, typed_so_far: str) -> List[str]:
        """Handle the generation of the function name.

        Args:
            typed_so_far (str): The characters typed so far for the function
                name.

        Returns:
            List[str]: A list of allowed next characters or strings for the
                name.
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

    def _match_number_value(
        self, remaining: str, is_integer: bool, separator: str, prompt_len: int
    ) -> tuple[bool, str, List[str]]:
        """Validate partial or complete number/integer generation.

        Args:
            remaining (str): The characters generated so far for this value.
            is_integer (bool): True if the expected type is an integer, False
                if it is a float/number.
            separator (str): The character expected after this value (usually
                a comma or closing brace).
            prompt_len (int): Length of the prompt string to constrain early
                closing.

        Returns:
            tuple[bool, str, List[str]]: A tuple containing:
                - bool: True if the value is completely matched.
                - str: The updated remaining string after parsing this value.
                - List[str]: A list of allowed next tokens if incomplete.
        """
        start_unlock = (
            INTEGER_START_UNLOCK if is_integer else NUMBER_START_UNLOCK
        )
        cont_unlock = (
            INTEGER_CONT_UNLOCK if is_integer else NUMBER_CONT_UNLOCK
        )

        end_of_number = -1
        for pos, char in enumerate(remaining):
            if char in ",}":
                end_of_number = pos
                break

        if end_of_number == -1:
            if len(remaining) >= prompt_len:
                return False, remaining, [separator]
            if remaining == "":
                return False, remaining, [start_unlock]
            if not is_integer and '.' not in remaining:
                return False, remaining, [cont_unlock, "."]
            return False, remaining, [cont_unlock, separator]

        return True, remaining[end_of_number:], []

    def _match_boolean_value(
        self, remaining: str
    ) -> tuple[bool, str, List[str]]:
        """Validate partial or complete boolean generation.

        Args:
            remaining (str): The characters generated so far for this value.

        Returns:
            tuple[bool, str, List[str]]: A tuple containing:
                - bool: True if the boolean value is completely matched.
                - str: The updated remaining string after parsing this value.
                - List[str]: A list of allowed next tokens if incomplete.
        """
        for val in ("true", "false"):
            if remaining.startswith(val):
                return True, remaining[len(val):], []
        else:
            return False, remaining, [
                v[len(remaining):] for v in ("true", "false")
                if v.startswith(remaining)
            ]

    def _match_string_value(
        self, remaining: str, separator: str, prompt_len: int
    ) -> tuple[bool, str, List[str]]:
        """Validate partial or complete string generation.

        Args:
            remaining (str): The characters generated so far for this value.
            separator (str): The character expected after this value (usually
                a comma or closing brace).
            prompt_len (int): Length of the prompt string to constrain early
                closing.

        Returns:
            tuple[bool, str, List[str]]: A tuple containing:
                - bool: True if the string value is completely matched.
                - str: The updated remaining string after parsing this value.
                - List[str]: A list of allowed next tokens if incomplete.
        """
        if not remaining.startswith('"'):
            return False, remaining, ['"']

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
            close_chars = '"' + separator
            if len(remaining) >= prompt_len:
                return False, remaining, [close_chars]
            return False, remaining, [STRING_UNLOCK, '"', close_chars]

        return True, remaining[closing_quote + 1:], []

    def _handle_parameters(
        self, function_name: str, remaining: str, prompt_len: int
    ) -> List[str]:
        """Handle the generation of function parameters based on the schema.

        Args:
            function_name (str): The name of the function being called.
            remaining (str): The characters typed inside the
                parameters dictionary so far.
            prompt_len (int): Prompt lenght

        Returns:
            List[str]: A list of allowed next characters, strings, or unlock
                tokens.
        """
        func_schema = self._functions_map[function_name]
        param_list = list(func_schema.parameters.items())

        for index, (param_name, param_info) in enumerate(param_list):
            is_last = (index == len(param_list) - 1)
            separator = "}" if is_last else ","

            expected_key = f'"{param_name}": '
            if not remaining.startswith(expected_key):
                if expected_key.startswith(remaining):
                    return [expected_key[len(remaining):]]
                return []

            remaining = remaining[len(expected_key):]

            is_complete = False
            allowed_next: List[str] = []

            if param_info.type in ("number", "integer"):
                (is_complete, remaining, allowed_next) = (
                    self._match_number_value(
                        remaining,
                        param_info.type == "integer",
                        separator,
                        prompt_len
                    )
                )
            elif param_info.type == "boolean":
                (is_complete, remaining, allowed_next) = (
                    self._match_boolean_value(remaining)
                )
            elif param_info.type == "string":
                (is_complete, remaining, allowed_next) = (
                    self._match_string_value(remaining, separator, prompt_len)
                )

            if not is_complete:
                return allowed_next

            if remaining.startswith(separator):
                remaining = remaining[1:]
            elif not remaining:
                return [separator]
            else:
                return []

        expected_close = "}"
        if remaining == expected_close:
            return []
        if expected_close.startswith(remaining):
            return [expected_close[len(remaining):]]
        return []
