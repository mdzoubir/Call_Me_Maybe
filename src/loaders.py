import json
from typing import List

from src.models import FunctionDefinition, TestPrompt


def load_functions(file_path: str) -> List[FunctionDefinition]:
    with open(file_path, "r") as file:
        data = json.load(file)
    functions = []
    for item in data:
        func = FunctionDefinition(**item)
        functions.append(func)
    return functions


def load_prompts(file_path: str) -> List[TestPrompt]:
    with open(file_path, "r") as file:
        data = json.load(file)
    prompts = []
    for item in data:
        prompt = TestPrompt(**item)
        prompts.append(prompt)
    return prompts
