"""Data schema definitions and validation logic.

This module provides Pydantic models for functions and tests, guaranteeing
that incoming data adheres strictly to the required project formats.
"""
import re
import sys
import json
from typing import Any, Literal, List
from pydantic import (
    Field, BaseModel, ValidationError, ConfigDict, field_validator
)


def _reject_duplicate_keys(
    pairs: List[tuple[str, Any]]
) -> dict[str, Any]:
    """
    Python's default JSON parser silently keeps the *last* value when a
    key appears more than once.  This hook raises instead, catching
    malformed input files early.

    Args:
        pairs (List[tuple[str, Any]]): Ordered key-value pairs from a
            single JSON object.

    Returns:
        dict[str, Any]: A plain ``dict`` built from *pairs*.

    Raises:
        ValueError: If any key appears more than once.
    """
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"Duplicate key '{key}' in JSON object")
        seen[key] = value
    return seen


class FunctionParameter(BaseModel):
    """Schema for a single function parameter or return type.

    Attributes:
        type: The JSON-compatible type of this parameter.  One of
            ``"number"``, ``"string"``, or ``"boolean"``.
    """
    model_config = ConfigDict(extra='forbid')

    type: Literal["number", "string", "boolean", "integer"]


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

    @field_validator('description')
    @classmethod
    def check_description_not_empty(cls, v: str) -> str:
        """Validate that the description is not empty or whitespace only.

        Args:
            v: The description string to validate.

        Returns:
            The validated description string.

        Raises:
            ValueError: If the description is empty or whitespace only.
        """
        if not v.strip():
            raise ValueError(
                "Description cannot be empty or contain only whitespace"
            )
        return v

    @field_validator('parameters')
    @classmethod
    def validate_parameters(
        cls, v: dict[str, FunctionParameter]
    ) -> dict[str, FunctionParameter]:
        """Validate that parameters is non-empty and all names are valid.

        Args:
            v: A dictionary mapping parameter names to their schemas.

        Returns:
            The validated dictionary of parameters.

        Raises:
            ValueError: If the dict is empty.
        """
        if not v:
            raise ValueError("Function must have at least one parameter")
        for key in v.keys():
            if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', key):
                raise ValueError(
                    f"Invalid parameter name: '{key}'. "
                    "Must contain only letters, numbers, and underscores."
                )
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
        """Validate that the prompt is not empty or whitespace only.

        Args:
            v: The prompt string to validate.

        Returns:
            The validated prompt string.

        Raises:
            ValueError: If the prompt is empty or whitespace only.
        """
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
        file_path (str): Path to the JSON file containing test prompts.

    Returns:
        List[FunctionCallingTest]: A list of ``FunctionCallingTest`` objects.
    """
    try:
        with open(file_path, 'r') as f:
            data_list = json.load(
                f, object_pairs_hook=_reject_duplicate_keys
            )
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
    """Load and parse a functions definition JSON file.

    Args:
        file_path (str): Path to the functions_definition.json file.

    Returns:
        List[FunctionDefinition]: A list of FunctionDefinition objects.
    """
    try:
        with open(file_path, 'r') as f:
            data_list = json.load(
                f, object_pairs_hook=_reject_duplicate_keys
            )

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
