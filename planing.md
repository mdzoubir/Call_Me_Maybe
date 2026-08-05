# FINAL Complete Study & Build Plan — "Call Me Maybe" (v4, fully audited)

This version was built by checking three things against each other, line by
line: (1) the project PDF, chapter by chapter, (2) everything discussed
across this whole conversation, and (3) the two earlier study plans. This
supersedes both `roadmap-function-calling-project.md`,
`full-study-roadmap.md`, and `merged-study-plan.md` — use this one only.

**What's genuinely new here** (not just reshuffled): function calling
restored as its own topic (§4, was dropped in the last merge); a subtle but
important point that the function *name* itself must also be chosen by
constrained decoding, not just its parameters (§6); and an entire new
Part B — a line-by-line checklist against the PDF's specific requirements
(exact README first line, exact output-file rules, performance targets,
named edge cases, repo contents, bonus list) that no earlier version had.

---

# PART A — Concepts to Learn

### §0. Foundations — what an LLM actually is
**What's inside:** A neural network is layers of simple numeric units
connected by weighted connections — a plain math function, nothing
mystical. An LLM is a neural network trained to do one job: given a
sequence of tokens, predict the probability of what comes next. Chat, code
generation, function calling — all of it is that one job, repeated. This is
also where "why numbers, not raw text" comes from: math only operates on
numbers, so text must become numbers first — which is exactly why
tokenization (§1) exists.
**Resources:**
- 3Blue1Brown — *"But what is a neural network? | Deep Learning Chapter
  1"* (YouTube) — start here if neural networks themselves are new.
- 3Blue1Brown — *"But what is a GPT? | Deep Learning Chapter 5"* — what
  specifically makes a network an "LLM": predict → sample → repeat.

### §1. Tokenization (BPE, vocabulary, encode/decode)
**What's inside:** Text → subword chunks → integer IDs, via a fixed
vocabulary. This is a trade-off, not a pure size reduction: word-level
tokenization needs an unbounded vocabulary (breaks on unseen words);
character-level keeps the vocabulary tiny but makes sequences very long.
Subword tokenization keeps the vocabulary fixed and bounded (tens of
thousands of entries) while keeping sequences short, because common words
stay whole (one token) and only rare/long words split into familiar
pieces. *Encoding* = text → IDs; *decoding* = IDs → text.
**Resources:**
- Andrej Karpathy — *"Let's build the GPT Tokenizer"* (YouTube, ~2h13m) —
  watch at least the first 30–40 min.
- Hugging Face LLM Course, Chapter 6 — BPE and WordPiece sections.
- **Tiktokenizer** (web tool, demoed in Karpathy's video) — paste
  sentences, watch them split live; try ones with numbers/punctuation.

### §2. LLM mechanics: logits, softmax, argmax, the generation loop
**What's inside:** The model outputs one float (logit) per vocabulary
token per step. Softmax turns those into a probability distribution.
Argmax (greedy) or sampling picks the next token. This repeats in a loop —
tokenize → get logits → pick token → append → repeat — feeding the whole
sequence-so-far back in each time (autoregression), until a stop condition.
**Resources:**
- StatQuest — *"Neural Networks Part 5: ArgMax and SoftMax"* (YouTube).
- Jay Alammar — *"The Illustrated Transformer"* (jalammar.github.io) —
  focus on the decoding section at the end.
- Hugging Face — *"Generation strategies"* docs page + blog *"How to
  generate text..."* (read-only references; you won't use this library).

### §3. Transformer internals — recommended, not required to pass
**What's inside:** How the model turns token IDs into logits internally:
embeddings represent tokens as vectors, self-attention lets tokens weigh
each other regardless of distance, feed-forward layers process each
position further, and this stack repeats many times.
**Resources:**
- 3Blue1Brown — *"But what is a GPT? | Chapter 5"* and *"Attention in
  transformers, visually explained | Chapter 6"*.
- *(The SDK does this for you — but you asked directly what a transformer
  is, and it's worth actually knowing what `get_logits_from_input_ids` is
  doing inside.)*

### §4. Function calling — what it is and why it's needed
**What's inside:** Function calling means the model outputs the *name* of
a function plus its *arguments* as structured data, instead of answering
in prose — for "What is the sum of 40 and 2?" the goal isn't the text
"42", it's `{"name": "fn_add_numbers", "parameters": {"a": 40, "b": 2}}`.
Free-text prompting alone isn't reliable enough for this: a 0.6B model
asked to "please output JSON" might succeed only ~30% of the time. That
reliability gap is exactly what constrained decoding (§7) closes.
**Resource:** No external resource needed — this is explained directly in
your project PDF, Chapters III.1–III.3. Re-read those three pages now,
with everything else here as context.

### §5. JSON grammar as a state machine
**What's inside:** Exactly which characters/tokens are legal at each point
while writing valid JSON — after `{`: a `"` or whitespace; after a
complete key-value pair: a `,` or `}`; etc.
**Resource:** **json.org** — the official JSON spec, presented as railroad
diagrams for every construct. Read it slowly, tracing each diagram against
a real example. The single most precise resource for this exact step.

### §6. Schema-aware grammars — including a subtlety most people miss
**What's inside:** Two layers of constraint have to combine: (1) generic
JSON validity (§5), and (2) per-parameter type constraints from
`functions_definition.json`. **A third, easy-to-miss piece:** the function
**name** itself must *also* be chosen via constrained decoding, not decided
beforehand by keyword-matching — the project explicitly forbids
"heuristics or any other sort of medieval magic" for function selection
(PDF, IV.3.1). Practically: your grammar's first real decision point
(right after `"name": "`) must be constrained to *only* the set of valid
function names in `functions_definition.json` — like an `enum` — *before*
you even get to that function's specific parameter grammar.
**Resource:** No single external resource covers this exact combination —
it's the project-specific synthesis of §4 + §5 + your schema file. Sketch
it on paper: draw the full decision tree from `{` through the name-choice
branch (one path per valid function) into that function's own
parameter-value branches, down to the closing `}}`.

### §7. Constrained decoding / logit masking (the core technique)
**What's inside:** At each generation step: get logits → use your
grammar's current state (§5+§6) to determine which tokens keep the output
validly progressing → mask everything else to `-inf` → pick from what's
left.
**Resources, in this order:**
1. Brandon T. Willard & Rémi Louf — **"Efficient Guided Generation for
   Large Language Models"** (arXiv:2307.09702, 2023) — the actual paper
   behind this technique. Read at least the abstract + intro/method.
2. Sachin Kalsi, Towards AI — **"Constrained Decoding: Forcing LLMs to
   Respect Your Taxonomy"** — concrete, code-illustrated trie-masking
   walkthrough; good bridge from paper to your own code.
3. llama.cpp — **GBNF grammar README**
   (github.com/ggml-org/llama.cpp, `grammars/README.md`).
4. **(Stretch — Week 6, not before)** — dottxt-ai/outlines on GitHub —
   skim the real source once you understand the concept, as a
   compare-against-production exercise.

### §8. Python tooling required by the project
**Resources:**
- **Pydantic** — official docs, "Models" page.
- **Type hints + mypy** — official docs/cheat sheet; test
  `mypy --strict` on a dummy file first.
- **uv** — official Astral docs — `uv init`, `uv add`, `uv sync`, `uv run`.
- **flake8** — official quickstart docs.
- **Makefile basics** — search "makefiletutorial.com".
- **pdb** (Python's built-in debugger) — search "python pdb module" —
  needed for the Makefile's `debug` target specifically.
- **pytest** — official "Get Started" docs.

### §9. Software-engineering practices the project explicitly requires
**What's inside:** Every failure mode — bad/missing JSON files, malformed
input, wrong types — must be caught with `try/except` and a clear message;
the program must never crash. Testing isn't generic either: the PDF names
specific edge cases to cover (V.6): empty strings, large numbers, special
characters, wrong types, ambiguous prompts, and functions with multiple
parameters.
**Resources:** Python docs — "errors and exceptions tutorial",
"context managers / with statement"; pytest "Get Started" docs; **PEP
257** (official docstring convention spec).

---

# PART B — Project Requirements Checklist

*(Not "things to learn" — things to not forget. Cross-checked against
every chapter of the PDF.)*

### Environment & tooling
- [ ] Python 3.10+
- [ ] Runnable via `uv sync` alone (that's all the reviewer/moulinette runs)
- [ ] Makefile targets: `install`, `run`, `debug` (via `pdb`), `clean`,
      `lint` (`flake8 .` + the exact `mypy` flags below), optional
      `lint-strict` (`mypy . --strict`)
- [ ] `mypy` flags for `lint`: `--warn-return-any --warn-unused-ignores
      --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`
- [ ] `.gitignore` excluding Python artifacts (`__pycache__`, `.mypy_cache`, etc.)
- [ ] `flake8 .` clean

### Allowed / forbidden
- [ ] Allowed packages: `numpy`, `json`, `pydantic`
- [ ] Forbidden: `dspy`, `pytorch`, `huggingface`, `transformers`,
      `outlines`, or anything similar
- [ ] No private methods/attributes of `llm_sdk`
- [ ] `llm_sdk/` copied alongside `src/`, not installed from elsewhere

### The SDK — quick cheat sheet
| Method | Returns |
|---|---|
| `get_logits_from_input_ids(input_ids: List[int])` | `List[float]` |
| `get_path_to_vocab_file()` | `str` |
| `encode(text: str)` | `Tensor` |
| `decode(token_ids: List[int])` *(optional)* | `str` |

### Input files (`data/input/`)
- [ ] `functions_definition.json` — array of `{name, description,
      parameters: {argname: {type}}, returns: {type}}`
- [ ] `function_calling_tests.json` — array of `{"prompt": "..."}`
- [ ] Both may be malformed or absent at review time — the PDF explicitly
      warns test data will differ from the examples; don't hardcode

### Output file (`data/output/function_calling_results.json`)
- [ ] Valid JSON, no trailing commas, no comments
- [ ] Array of objects with **exactly** 3 keys each: `prompt`, `name`,
      `parameters` — nothing more, nothing less
- [ ] `parameters` types match the schema exactly
- [ ] `name` chosen by the LLM via constrained decoding — not heuristics (§6)

### Performance targets to actually test against
- [ ] 90%+ correct function selection + argument extraction
- [ ] 100% valid, schema-compliant JSON — every output, not "usually"
- [ ] All test prompts processed in under 5 minutes on standard hardware
- [ ] Explicitly tested: empty strings, large numbers, special characters,
      wrong types, ambiguous prompts, multi-parameter functions

### README.md — exact requirements
- [ ] First line, italicized, **exact wording**: *This project has been
      created as part of the 42 curriculum by <login1>[, <login2>[,
      <login3>[...]]].*
- [ ] Sections: Description, Instructions, Resources — **including how AI
      was used, for which tasks, which parts** (keep a running log while
      you build; this satisfies Chapter II's AI-use rules directly)
- [ ] Project-specific sections: Algorithm explanation, Design decisions,
      Performance analysis, Challenges faced, Testing strategy, Example usage
- [ ] Written in English

### Repository contents at submission
- [ ] `src/`
- [ ] `pyproject.toml` + `uv.lock`
- [ ] `llm_sdk/`
- [ ] `data/input/` (test files, for demonstration)
- [ ] `README.md`
- [ ] **NOT** `data/output/` — generated during review, don't commit it

### The defense — why this matters more than passing lint
The PDF warns twice, in two different chapters, about the same risk from
two angles: Chapter II says pasting AI code you can't explain costs you
credibility and the project during peer evaluation; Chapter VIII says you
may be asked to make a **live modification** to your own code, on the
spot, during evaluation. Both point at the same thing — build real
understanding as you go, which is the entire reason this plan is
structured around building small pieces yourself instead of reading
straight through to a finished solution.

### Bonus (optional — attempt only once the core passes reliably)
Multiple models beyond Qwen3-0.6B · avoid `encode`/`decode` in main code,
use `get_logits_from_input_ids` + the vocab file directly instead ·
advanced error recovery · caching/batching for speed · a comprehensive
test suite · visualizing the generation process · nested function
arguments · a public `encode`/`decode` implementation that demonstrates
its integration with your constrained decoder. Must be actually working
and demonstrable — not just described in the README.

---

# PART C — The Build-As-You-Learn Weekly Plan

Each week pairs a short reading list (§ numbers refer to Part A) with a
concrete script built against the real project files. Don't move on until
that week's script actually runs.

### Week 1 — Motivation, environment, tokenizer basics
- Read §4 first (5 min) — re-read PDF III.1–III.3 so you know *why*
  you're about to spend a week on tokenizers.
- Read/watch §0 (if neural nets are new), then §1 (Karpathy's video).
- Set up: git repo, `uv` project, Makefile skeleton with **all** targets
  as stubs (incl. `debug` via `pdb`), `.gitignore`, install
  `numpy`/`pydantic`/`flake8`/`mypy`.
- **Build:** script that `encode()`s a prompt, prints the token IDs,
  decodes them back if possible, and manually cross-references a couple
  of IDs against the vocab file from `get_path_to_vocab_file()`.

### Week 2 — Vanilla generation loop (no constraints yet)
- Read/watch §2.
- **Build:** a `while` loop — `get_logits_from_input_ids` →
  `numpy.argmax` → append → repeat until a max length. Let it generate
  freely; don't worry about JSON validity yet.

### Week 3 — Grammar on paper + schema parsing (incl. the name-selection point)
- Read §5 (json.org) and §6 — draw the **full** diagram including the
  outer name-selection branch, not just one function's parameters.
- Read §8's Pydantic docs.
- **Build:** pydantic models loading and validating both
  `functions_definition.json` and `function_calling_tests.json`.

### Week 4 — The masking engine: hardcoded first, then dynamic
- Read §7 (Willard & Louf paper + Towards AI article).
- **Build, in two steps — don't skip the first:**
  1. **Hardcode a fixed target.** Force the model to generate exactly
     `{"test": 123}` by masking everything else to `-inf` at each step.
     Proves the masking mechanism works, isolated from grammar complexity.
  2. **Generalize.** Replace the hardcoded target with your Week 3 schema
     — masking must now cover *both* the function-name choice (§6's enum
     point) *and* that function's parameter types.

### Week 5 — Full pipeline, testing, performance, submission
- Wire CLI (`--functions_definition`, `--input`, `--output`), real file
  I/O, `try/except` + context managers everywhere (§9).
- Write `pytest` tests aimed specifically at Part B's named edge cases.
- Run `flake8` and `mypy --strict`; fix everything.
- **Benchmark against Part B's performance targets** — time a full run,
  confirm 100% valid JSON across every output, not just a sample.
- Write `README.md` hitting every item in Part B's README checklist
  exactly, including the precise first line.
- Check your repo against Part B's submission checklist exactly,
  including `.gitignore` and *not* committing `data/output/`.

### Week 6 (optional) — Bonus
- Pick from Part B's bonus list, only once Week 5's core is reliably
  passing. If attempting "recode the tokenizer": stop calling
  `encode`/`decode` in your main code and rely only on
  `get_logits_from_input_ids` + the vocab file (§7, resource 4, is your
  reference implementation to compare against once done).

---

## The one rule that applies throughout
Papers, blogs, and library source code using `outlines`, `transformers`,
or `pytorch` are fine to *learn the idea* from. None of it gets imported
into your project — only `numpy`, `json`, and `pydantic` are allowed.
Understanding the technique, then rebuilding it yourself from scratch, is
the actual skill being graded — and the thing that gets you through a live
code-modification request during your defense.
