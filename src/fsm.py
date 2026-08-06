from typing import List

from src.schema import FunctionDefinition


class JSONTracker:
    def __init__(self, function_definitions: List[FunctionDefinition]) -> None:
        self.functions = {fn.name: fn for fn in function_definitions}
        self.prefix: str = '{"name": "'

    def get_allowed_next(self, current_sequence: str) -> List[str]:
        if not current_sequence:
            return [self.prefix]
        if self.prefix.startswith(current_sequence):
            return [self.prefix[len(current_sequence):]]
        if not current_sequence.startswith(self.prefix):
            return []

        active_string = current_sequence[len(self.prefix):]  # all after the self.prefix

        if '"' not in active_string:
            valid_next = []
            for valide_name in self.functions.keys():
                if valide_name.startswith(active_string):
                    valid_next.append(valide_name[len(active_string):])
            return valid_next

        parts = active_string.split('"')
        func_name = parts[0]
        if func_name not in self.functions:
            return []

        bridge = '", "parameters": {'
        after_name = active_string[len(func_name):]

        if bridge.startswith(after_name):
            return [bridge[len(after_name):]]
        if not after_name.startswith(bridge):
            return []

        inside_params = after_name[len(bridge):]
        current_fn = self.functions[func_name]
        if not current_fn.parameters:
            closing = '}}'
            if closing.startswith(inside_params):
                return [closing[len(inside_params):]]
            return []
        first_param_name = list(current_fn.parameters.keys())[0]
        excepted_key = f'"{first_param_name}": '
        if len(inside_params) < len(excepted_key):
            if excepted_key.startswith(inside_params):
                return [excepted_key[len(inside_params):]]
            return []
        return []
