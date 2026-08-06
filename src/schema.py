import sys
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

    Any error here is treated as fatal: this file defines what the
    program is capable of doing, so a broken entry means the program
    exits immediately with a clear message rather than continuing with
    an incomplete or unpredictable set of functions.

    Args:
        file_path: Path to the functions_definition.json file.

    Returns:
        A list of FunctionDefinition objects. Does not return on
        failure — exits the program instead.
    """
    try:
        with open(file_path, 'r') as f:
            data_list = json.load(f)

        if not isinstance(data_list, list):
            print(
                f"[ERROR] Expected a JSON array in {file_path}",
                file=sys.stderr
            )
            sys.exit(1)

        result: List[FunctionDefinition] = []
        for index, item in enumerate(data_list):
            try:
                result.append(FunctionDefinition(**item))
            except (ValidationError, TypeError) as e:
                print(
                    f"[ERROR] Invalid function definition at index {index} "
                    f"in {file_path}: {e}",
                    file=sys.stderr,
                )
                sys.exit(1)

        return result

    except FileNotFoundError:
        print(f"[ERROR] File not found: {file_path}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Invalid JSON in {file_path}: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
