import json
from typing import Literal, List
from pydantic import BaseModel, ValidationError


class FunctionParameter(BaseModel):
    """Represents a single function parameter or return type."""

    type: Literal["number", "string", "boolean"]


class FunctionDefinition(BaseModel):
    """Represents a complete function definition from the schema file."""

    name: str
    description: str
    parameters: dict[str, FunctionParameter]
    returns: FunctionParameter


def load_functions_definition(file_path: str) -> List[FunctionDefinition]:
    """
    Load and parse a functions definition JSON file.

    Args:
        path: Path to the functions_definition.json file.

    Returns:
        A list of FunctionDefinition objects, or empty list on failure.
    """
    try:
        with open(file_path, 'r') as f:
            data_list = json.load(f)
        result: List[FunctionDefinition] = []
        for item in data_list:
            result.append(FunctionDefinition(**item))
        return result

    except FileNotFoundError:
        print(f"[ERROR] File not found: {file_path}")
        return []

    except json.JSONDecodeError as e:
        print(f"[ERROR] Invalid JSON in {file_path}: {e}")
        return []

    except ValidationError as e:
        print(f"[ERROR] Schema validation failed in {file_path}: {e}")
        return []
