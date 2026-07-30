import argparse
import os
import sys
import json

from pydantic import BaseModel, ValidationError, field_validator


class Parsing(BaseModel):
    functions_definition: str = "data/input/functions_definition.json"
    input: str = "data/input/function_calling_tests.json"
    output: str = "data/output/function_calling_results.json"

    @field_validator("functions_definition", "input")
    def validate_path(cls, f: str) -> str:
        exist = os.path.exists(f)
        if not exist:
            raise ValueError(f"file not found: {f}")
        return f

    @field_validator("output")
    def validate_output(cls, file_path: str) -> str:
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return file_path

    @field_validator("functions_definition", "input")
    def validate_json(cls, file_path: str) -> str:
        try:
            with open(file_path, "r") as file:
                json.load(file)
            print("Success: JSON syntax is valid.")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON syntax in {file_path}: {e}")
        return file_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="function calling")
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
    )
    parser.add_argument(
        "--input", type=str, default="data/input/function_calling_tests.json"
    )
    parser.add_argument(
        "--output", type=str, default="data/output/function_calling_results.json"
    )
    args = parser.parse_args()
    try:
        settings = Parsing(
            functions_definition=args.functions_definition,
            input=args.input,
            output=args.output,
        )
    except ValidationError as e:
        print("error :", e)
        sys.exit(1)
    print(settings)
