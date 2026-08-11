import sys
import json
from typing import Literal, List
from pydantic import BaseModel, ValidationError


class FunctionParameter(BaseModel):
    """Schema for a single function parameter or return type.

    Attributes:
        type: The JSON-compatible type of this parameter.  One of
            ``"number"``, ``"string"``, or ``"boolean"``.
    """

    type: Literal["number", "string", "boolean"]


class FunctionDefinition(BaseModel):
    """Schema for a complete function definition loaded from JSON.

    Attributes:
        name: Unique identifier used to call the function, e.g.
            ``"fn_add_numbers"``.
        description: Human-readable description of what the function
            does, included in the model prompt.
        parameters: Ordered mapping of parameter name to its
            ``FunctionParameter`` schema.
        returns: The ``FunctionParameter`` describing the return type.
    """

    name: str
    description: str
    parameters: dict[str, FunctionParameter]
    returns: FunctionParameter


class FunctionCallingTest(BaseModel):
    """A single test case loaded from the function-calling test file.

    Attributes:
        prompt: The natural-language instruction the model must respond
            to by producing a structured JSON function call.
    """

    prompt: str


def load_function_calling_tests(
        file_path: str
) -> List[FunctionCallingTest]:
    """Load and parse the function-calling test prompts from a JSON file.

    Reads a JSON array of objects, each of which must have at least a
    ``"prompt"`` key.  Any parsing or validation error is treated as
    fatal: the program exits immediately with a descriptive message.

    Args:
        file_path: Path to the JSON file containing test prompts,
            e.g. ``"data/input/function_calling_tests.json"``.

    Returns:
        A list of ``FunctionCallingTest`` objects.  Does not return on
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

        result = []
        for index, item in enumerate(data_list):
            try:
                result.append(FunctionCallingTest(**item))
            except (ValidationError, TypeError) as e:
                print(
                    f"[ERROR] Invalid function calling test at index {index} "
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

        result = []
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
