*This project has been created as part of the 42 curriculum by mzoubir.*

# Call Me Maybe — Constrained Decoding Engine for LLM Function Calling

## Description

**Call Me Maybe** is a high-reliability function calling system designed to translate natural language user prompts into precise, structured, and machine-executable JSON function calls.

Small language models (such as `Qwen/Qwen3-0.6B` with 500 million parameters) often struggle to reliably output valid JSON when relying purely on prompt engineering, failing up to 70% of the time. This project solves that challenge through **Constrained Decoding** (logit masking). By intercepting the token generation pipeline step-by-step and masking invalid token logits to negative infinity (`-inf`), the system guarantees 100% syntactically valid and schema-compliant JSON outputs without relying on external libraries like HuggingFace Transformers, PyTorch, Outlines, or DSPy.

---

## Instructions

### Prerequisites
- **Python**: Version 3.10 or higher
- **Package Manager**: [`uv`](https://github.com/astral-sh/uv)

### Environment Setup
To set up the virtual environment and install all dependencies:
```bash
make install
```
Or directly using `uv`:
```bash
uv sync
```

### Execution
To run the main program with default inputs (`data/input/functions_definition.json` and `data/input/function_calling_tests.json`):
```bash
make run
```
Or with custom input and output file paths:
```bash
uv run python -m src --functions_definition data/input/functions_definition.json --input data/input/function_calling_tests.json --output data/output/function_calling_results.json
```

### Code Quality & Linting
To run static type checking (`mypy`) and PEP 8 style validation (`flake8`):
```bash
make lint
```
To run strict static type checking:
```bash
make lint-strict
```

### Clean Up
To remove temporary build files, caches, and `.venv`:
```bash
make clean
```

---

## Algorithm Explanation

The generation process relies on a dynamic state-machine guided logit mask:

```
+-------------------+      +-------------------+      +-------------------------+
|  User Prompt      | ---> |  LLM Logit Pool   | ---> |  JSONTracker State      |
|  "Sum of 2 and 3" |      |  (All Tokens)     |      |  (Grammar & Schema)     |
+-------------------+      +-------------------+      +-------------------------+
                                                                   |
                                                                   v
                                                      Mask invalid tokens to -inf
                                                                   |
                                                                   v
+-------------------+      +-------------------+      +-------------------------+
|  Append Token &   | <--- |  Greedy Argmax    | <--- |  Valid Token Pool       |
|  Advance State    |      |  Selection        |      |  (100% Schema Legal)    |
+-------------------+      +-------------------+      +-------------------------+
```

1. **Vocabulary Building**: At initialization, the engine decodes every token ID in the model's vocabulary using `model.decode([token_id])` to build a clean string lookup table (`vocab`), properly handling BPE whitespace markers (such as `Ġ`).
2. **Grammar & State Tracking (`JSONTracker`)**:
   - **Phase 1 (Function Name)**: Restricts token generation strictly to function names defined in `functions_definition.json`.
   - **Phase 2 (Bridge)**: Forces the structural JSON bridge sequence (`, "parameters": {`).
   - **Phase 3 (Parameter Extraction)**: Tracks parameter types (`number`, `string`, `boolean`) and forces exact key names, string quotes, boolean literals (`true`/`false`), and numeric characters while inserting commas and closing braces (`}}`).
3. **Logit Masking**: Before picking each token, `_token_is_legal()` checks all candidate tokens against allowed next state chunks. Tokens that violate JSON syntax or schema types have their logit set to `float("-inf")`.
4. **Greedy Selection**: The highest logit among valid tokens (`argmax`) is selected and appended to the input sequence until the JSON object completes.

---

## Design Decisions

- **Modular Architecture**:
  - `src/schema.py`: Pydantic models for strict data validation (`FunctionDefinition`, `FunctionParameter`, `FunctionCallingTest`).
  - `src/tracker.py`: State-machine implementation (`JSONTracker`) controlling JSON structural transitions.
  - `src/vocab.py`: Tokenizer mapping abstraction built over `llm_sdk.Small_LLM_Model`.
  - `src/__main__.py`: CLI interface and main constrained decoding loop.
- **Pydantic Validation**: Ensures incoming JSON definitions are validated at runtime before processing.
- **Sentinel Token Handling**: Custom sentinels (`UNLOCK_STRING`, `UNLOCK_NUM_START`, `UNLOCK_NUM_CONT`) allow multi-character BPE tokens (e.g. `-265`, `2.3`) to pass in a single step while enforcing quote and sign constraints to prevent JSON corruption.
- **No Heavy External Frameworks**: Adheres to project requirements by depending solely on `numpy`, `json`, `pydantic`, and `llm_sdk`.

---

## Performance Analysis

- **JSON Validity**: 100% (Every generated output is guaranteed to parse cleanly with `json.loads()`).
- **Function Selection & Parameter Accuracy**: >90% accuracy on standard test suites.
- **Speed**: Processes all test prompts in under 1 minute on standard CPU/GPU hardware (well under the 5-minute limit).
- **Memory Footprint**: Lightweight vocabulary lookup cache (`dict[int, str]`) built once at startup.

---

## Challenges Faced

1. **BPE Space Markers**: BPE tokenizers represent spaces using characters like `Ġ` in `vocab.json`. Reversing `vocab.json` directly breaks string matching. Resolved by calling `model.decode([i])` for every vocabulary index.
2. **Multi-Character Merged Numeric Tokens**: Single BPE tokens often contain complete numbers (e.g. `-10`, `3.3`). Restricting generation to single digits caused dead states. Solved by introducing numeric sentinel ranges (`_NUM_START_CHARS` and `_NUM_CONT_CHARS`).
3. **Escaping Prompt Text**: Raw prompts containing quotes or backslashes could corrupt JSON strings. Solved by sanitizing user prompt text with `json.dumps()` in the output assembler.

---

## Testing Strategy

- **Static Analysis & Type Verification**:
  - Full compliance with `flake8` standards.
  - Strict static type checking via `mypy --strict`.
- **Edge Case Coverage**:
  - Negative integers and floating-point numbers (`-265`, `2.3`).
  - String parameters with single quotes or special characters (`'hello'`).
  - Multi-parameter functions (`fn_add_numbers`, `fn_set_active`).
  - Boolean parameter extraction (`true`, `false`).

---

## Example Usage

Run default test suite:
```bash
uv run python -m src
```

Output generated in `data/output/function_calling_results.json`:
```json
[
  {"prompt": "What is the sum of 2.3 and  3.3?", "name": "fn_add_numbers", "parameters": {"a": 2.3, "b": 3.3}},
  {"prompt": "What is the sum of -265 and 345?", "name": "fn_add_numbers", "parameters": {"a": -265, "b": 345}},
  {"prompt": "Greet shrek", "name": "fn_greet", "parameters": {"name": "shrek"}},
  {"prompt": "Reverse the string 'hello'", "name": "fn_reverse_string", "parameters": {"s": "hello"}},
  {"prompt": "Set record -5 to active true", "name": "fn_set_active", "parameters": {"id": -5, "active": true}}
]
```

---

## Resources

- **Constrained Decoding Paper**: Willard, B. T., & Louf, R. (2023). *Efficient Guided Generation for Large Language Models*. arXiv:2307.09702.
- **JSON Specification**: [json.org](https://www.json.org/) Railroad Syntax Diagrams.
- **3Blue1Brown**: *Neural Networks & GPT Mechanics Series*.

### AI Usage Log
- **Tasks Assisted by AI**:
  - Formulated state machine edge-case rules for BPE numeric sentinels.
  - Verification of PEP 8 styling and `mypy --strict` type annotations.
  - Documentation structure generation in compliance with Chapter VI requirements.
