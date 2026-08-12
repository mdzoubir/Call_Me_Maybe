import re
import sys
import json
from typing import Literal, List
from pydantic import (
    Field, BaseModel, ValidationError, ConfigDict, field_validator
)


class FunctionParameter(BaseModel):
    """Schema for a single function parameter or return type.

    Attributes:
        type: The JSON-compatible type of this parameter.  One of
            ``"number"``, ``"string"``, or ``"boolean"``.
    """
    model_config = ConfigDict(extra='forbid')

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
    model_config = ConfigDict(extra='forbid')

    name: str = Field(pattern=r'^[a-zA-Z_][a-zA-Z0-9_]*$')
    description: str
    parameters: dict[str, FunctionParameter]
    returns: FunctionParameter

    @field_validator('parameters')
    @classmethod
    def validate_parameter_names(
        cls, v: dict[str, FunctionParameter]
    ) -> dict[str, FunctionParameter]:
        for key in v.keys():
            if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', key):
                raise ValueError(
                    f"Invalid parameter name: '{key}'."
                    "Must contain only letters, numbers, and underscores.")
        return v


class FunctionCallingTest(BaseModel):
    """A single test case loaded from the function-calling test file.

    Attributes:
        prompt: The natural-language instruction the model must respond
            to by producing a structured JSON function call.
    """
    model_config = ConfigDict(extra='forbid')

    prompt: str

    @field_validator('prompt')
    @classmethod
    def check_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError(
                "Prompt cannot be empty or contain only whitespace"
            )
        return v


def load_function_calling_tests(
        file_path: str
) -> List[FunctionCallingTest]:
    """Load and parse the function-calling test prompts from a JSON file.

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
        if len(data_list) == 0:
            print(
                f"[ERROR] JSON array cannot be empty in {file_path}",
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

        if len(data_list) == 0:
            print(
                f"[ERROR] JSON array cannot be empty in {file_path}",
                file=sys.stderr
            )
            sys.exit(1)
        result = []
        seen_names = set()
        for index, item in enumerate(data_list):
            try:
                func_def = FunctionDefinition(**item)
                if func_def.name in seen_names:
                    print(
                        f"[ERROR] Duplicate function name '{func_def.name}' "
                        f"found at index {index} in {file_path}",
                        file=sys.stderr
                    )
                    sys.exit(1)
                seen_names.add(func_def.name)
                result.append(func_def)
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
