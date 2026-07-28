from pydantic import BaseModel, field_validator
import os


class Parsing(BaseModel):
    functions_definition: str = "data/input/functions_definition.json"
    input: str = "data/input/function_calling_tests.json"
    output: str = "data/output/function_calling_results.json"

    @field_validator("functions_definition", "input")
    def validate_path(cls, f: str) -> str:
        exist = os.path.exists(f)
        if not exist:
            raise ValueError(f"File not found: {f}")
        return f

    @field_validator("output")
    def validate_output(cls, f: str) -> str:
        parent = os.path.dirname(f)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return f


if __name__ == "__main__":
    Parsing(output="data/output/results.json")
