# NLP vs. LLM — Full Concept Notes

> Context: Call Me Maybe project (constrained decoding engine — Qwen3-0.6B)

---

## Table of Contents

1. [What is NLP?](#1-what-is-nlp)
2. [What is an LLM?](#2-what-is-an-llm)
3. [The Evolution from NLP to LLM](#3-the-evolution-from-nlp-to-llm)
4. [NLP vs. LLM at a Glance](#4-nlp-vs-llm-at-a-glance)
5. [How Qwen3-0.6B Works — Step by Step](#5-how-qwen3-06b-works--step-by-step)
6. [After the Logits — Decoding Strategies](#6-after-the-logits--decoding-strategies)
7. [What is an FSM?](#7-what-is-an-fsm)
8. [Why the Distinction Matters for This Project](#8-why-the-distinction-matters-for-this-project)
9. [The Determinism Nuance — Small Models](#9-the-determinism-nuance--small-models)

---

## 1. What is NLP?

**Natural Language Processing (NLP)** is the field of getting computers to work with human language.

The core problem: human language is **ambiguous, contextual, and messy**. Computers need structure. NLP is the set of techniques to impose or extract structure from text.

### The Classical NLP Pipeline (old school)

Rules were written **manually** by humans — hardcoded, brittle, one task at a time:

```
Raw text
   ↓
Tokenization        → split "I'm running" into ["I", "'m", "running"]
   ↓
POS Tagging         → label each token: noun, verb, adjective, etc.
   ↓
Parsing             → build a grammar tree showing sentence structure
   ↓
NER                 → find named entities: "Mohamed" = person, "Morocco" = location
   ↓
Sentiment / Intent  → is this positive? a question? a command?
```

> **Keyword — Tokenization:** splitting raw text into smaller units (tokens). A token is not always a full word — "I'm" becomes ["I", "'m"]. This is the very first step before any processing.

> **Keyword — POS Tagging (Part-of-Speech):** labeling each token with its grammatical role. "running" = verb, "cat" = noun. Helps the system understand sentence structure.

> **Keyword — NER (Named Entity Recognition):** identifying real-world objects in text — people, places, dates, organizations.

> **Keyword — Deterministic:** the same input always produces the same output. No randomness. Classic NLP is fully deterministic because the logic is explicit rules written by humans.

Each step was a separate model or rule system. Tons of hand-crafted filters, one task at a time.

---

## 2. What is an LLM?

**Large Language Model (LLM)** — a neural network trained on massive amounts of text to **predict the next token**.

That's the core definition. Instead of hand-written rules, the model **learns patterns from data**. The logic is not coded — it's encoded in billions of numerical parameters called **weights**.

> **Keyword — Neural Network:** a system of mathematical functions loosely inspired by the brain. It takes numbers in, multiplies them through layers of matrices, and produces numbers out. With enough data and training, those numbers encode knowledge.

> **Keyword — Weights / Parameters:** the numbers inside the model that were learned during training. When you run the model, you're doing matrix multiplications through these weights. They are the "memory" of everything the model learned.

> **Keyword — Token:** the basic unit the model works with. Not always a word — could be a subword, a punctuation mark, or a number. Qwen3-0.6B has a vocabulary of **151,936 possible tokens**.

> **Keyword — Probabilistic:** the model doesn't give one fixed answer. It outputs a **distribution of scores** over all possible next tokens. Something external (you, or a sampling strategy) decides which one to pick.

---

## 3. The Evolution from NLP to LLM

```
hardcoded rules (classical NLP era)
        ↓
     hand-written logic, brittle, one task at a time
        ↓
learned from data (neural NLP)
        ↓
     feed text, let the model find the patterns itself
        ↓
scaled massively (LLM)
        ↓
     same idea but trained on trillions of tokens → general purpose
```

The **goal** (predict the next token) is the same the whole time. LLMs just got very good at it by **learning instead of being programmed**.

---

## 4. NLP vs. LLM at a Glance

|              | Classical NLP                            | LLM                                      |
| ------------ | ---------------------------------------- | ---------------------------------------- |
| Logic source | Hand-written rules                       | Learned from data                        |
| Scope        | One task at a time                       | General purpose                          |
| Flexibility  | Brittle                                  | Robust                                   |
| Output       | Deterministic (same input = same output) | Probabilistic (distribution over tokens) |
| Example      | Regex parser, POS tagger                 | GPT, Qwen3-0.6B, Claude                  |

---

## 5. How Qwen3-0.6B Works — Step by Step

This is the full **forward pass** — what happens inside the model from raw text to the next token, using the exact numbers of Qwen3-0.6B.

```
Raw text prompt
        ↓
[Step 1]  Tokenization & Embedding      → [seq_len, 1024] matrix
        ↓
[Step 2]  Self-Attention (GQA)          → tokens look at each other
        ↓
[Step 3]  Feed-Forward Network          → knowledge lookup per token
        ↓
[Step 4]  Residual Connection + RMSNorm → add back + normalize
        ↓
        [repeat steps 2–4 × 28 layers]
        ↓
[Step 5]  Slice last token vector       → single [1024] vector
        ↓
[Step 6]  LM Head                       → [1024] × [1024, 151936]
        ↓
[Step 7]  Logits                        → [151,936] scores
        ↓
[Step 8]  FSM Intercept (JSONTracker)   → mask invalid tokens → -∞
        ↓
[Step 9]  Argmax                        → pick next token, append, repeat
```

---

### Step 1 — Tokenization & Embedding

**What happens:** The raw text prompt is split into tokens, each token is converted to an integer ID from the vocabulary, then each ID is replaced by a vector of **1,024 numbers** (its embedding).

```
"Call the weather API"
   → tokens:  ["Call", " the", " weather", " API"]
   → IDs:     [7592, 279, 9245, 9128]
   → vectors: each ID → a row of 1,024 numbers
   → result:  matrix of shape [4, 1024]
```

> **Keyword — Embedding:** a vector (list of numbers) that represents a token. These vectors are learned during training so that tokens with similar meanings end up with similar vectors. The model doesn't understand words — it understands numbers.

> **Keyword — Vocabulary (vocab_size = 151,936):** the full list of all tokens Qwen3-0.6B knows. Every possible output at each step is one of these 151,936 tokens.

> **Keyword — Matrix:** a 2D grid of numbers. A `[4, 1024]` matrix means 4 rows and 1,024 columns — one row per token, one column per dimension of the embedding.

---

### Step 2 — Self-Attention (GQA)

**What happens:** All token vectors look at each other and blend their information. This is how the model understands **context** — which words relate to which.

```
"The cat sat on the mat"
   ↓
"sat"  → strongly attends to "cat"  (who sat?)
"mat"  → strongly attends to "on"   (on what?)
"the"  → attends to what follows it (which "the"?)
   ↓
each vector absorbs context from the others
```

Qwen3-0.6B uses **Grouped Query Attention (GQA)**:

- **16 Query heads** — 16 different "perspectives" that ask questions about the context
- **8 Key-Value heads** — 8 shared memory banks that answer those questions
- **Head dimension: 128** — each head works with 128 numbers

> **Keyword — Attention:** a mechanism where each token computes a score against every other token ("how relevant is token X to me right now?"). High-scoring tokens contribute more to the current token's updated vector.

> **Keyword — Query / Key / Value (Q, K, V):** the three components of attention. Query = "what am I looking for?", Key = "what do I contain?", Value = "what do I contribute if selected?". The model learns all three.

> **Keyword — GQA (Grouped Query Attention):** an optimization where multiple query heads share the same key-value heads. Saves memory without losing much quality. Used in Qwen3-0.6B (16Q, 8KV).

> **Keyword — RoPE (Rotary Positional Embedding):** a technique to encode the **position** of each token (token 1, token 2, token 3...) into the attention computation. Without this, the model wouldn't know word order.

---

### Step 3 — Feed-Forward Network (FFN with SwiGLU)

**What happens:** After attention mixes context between tokens, each token vector is processed **independently** through a two-matrix network to look up memorized facts and patterns.

```
Each token vector [1024]
   ↓
Expand:   [1024] × matrix → [3072]    (test 3072 learned patterns simultaneously)
   ↓
Filter:   SwiGLU activation           (gate — kill useless patterns, keep relevant ones)
   ↓
Compress: [3072] × matrix → [1024]    (squish back to standard size)
```

> **Keyword — Feed-Forward Network (FFN):** a simple two-layer neural network applied to each token independently. No interaction between tokens here — just per-token knowledge lookup.

> **Keyword — intermediate_size = 3,072:** the expanded size inside the FFN. Bigger = more patterns the model can test at once. In larger models this is 16,384+. Qwen3-0.6B uses 3,072 because it's a small model.

> **Keyword — Activation Function (SwiGLU):** a mathematical gate applied after the expansion. It decides which numbers survive and which get zeroed out. SwiGLU is a modern, smooth version of the older ReLU. The "GLU" part means it uses two parallel paths — one acts as a gate controlling the other.

> **Keyword — SiLU (inside SwiGLU):** `SiLU(x) = x * sigmoid(x)`. Smooth curve that allows small negative values through (unlike ReLU which hard-zeros them). Better gradient flow = better training.

---

### Step 4 — Residual Connection + RMSNorm

**What happens:** The output of attention or FFN is **added back** to the original input vector before it entered that step. Then the result is **normalized**.

```
original vector (before attention)  →  [1024]
     +
output of attention                 →  [1024]
     =
updated vector                      →  [1024]   ← richer, but identity preserved
     ↓
RMSNorm                             → scale to stable range
```

> **Keyword — Residual Connection:** adding the input directly to the output. Prevents the model from "forgetting" what the token was while updating it with new context. Without this, deep networks lose information through many layers.

> **Keyword — RMSNorm (Root Mean Square Normalization):** scales the vector so its numbers stay in a stable range. Without normalization, numbers can explode or vanish after many layers of multiplication. Qwen3 uses `rms_norm_eps = 1e-6` for numerical stability.

This entire **Attention + FFN + Residual** cycle repeats **28 times** (28 layers). Each layer refines the token vectors further.

---

### Step 5 — Slice the Last Token Vector

**What happens:** After all 28 layers, the model discards all token vectors except the **last one**. Because of attention, the last token's vector has absorbed context from every previous token.

```
[seq_len, 1024] matrix
   ↓
keep only the last row
   ↓
single vector: [1024]
```

> **Why only the last?** The model is predicting **what comes next** after the full prompt. The last token represents "given everything I've seen, what should come next?" — it has attended to all previous tokens through all 28 layers.

---

### Step 6 — LM Head (Output Projection)

**What happens:** The single `[1024]` vector is multiplied by one final large matrix called the **Language Model Head**, sized `[1024, 151936]`.

```
[1024] × [1024, 151936] = [151936]
```

This projects the dense internal representation into the full vocabulary space — one score per possible next token.

> **Keyword — LM Head:** the final layer that converts the model's internal representation into vocabulary scores. It's just a matrix multiplication — but it's what turns "model understanding" into "token predictions."

---

### Step 7 — Logits

**What happens:** The result of the LM Head is a list of **151,936 numbers** — one score per token in the vocabulary. These are called **logits**.

```
vocab token 0:    -3.2   (very unlikely)
vocab token 1:     0.1
vocab token 2:     8.7   (very likely)
...
vocab token 151935: -1.4
```

> **Keyword — Logits:** raw, unnormalized scores. Not probabilities yet — just numbers that express relative likelihood. Can be negative or very large. Named after the "logit" function in statistics.

> **Keyword — Softmax:** converts logits into proper probabilities that sum to 1. `softmax(x_i) = exp(x_i) / sum(exp(x_j))`. Higher logit = higher probability. Not always used explicitly — argmax works directly on logits.

---

### Step 8 — FSM Intercept (JSONTracker)

**What happens:** This is the Call Me Maybe layer. Before any token is picked, the `JSONTracker` FSM checks its current JSON grammar state and **forces invalid token scores to -∞**.

```
current FSM state: INSIDE_OBJECT, expecting a key
   ↓
JSONTracker scans all 151,936 logits
   ↓
tokens that are NOT valid JSON keys → score set to -∞
tokens that ARE valid JSON keys     → score left unchanged
   ↓
argmax now can only pick a valid key token
```

> **Keyword — Masking:** setting a logit to `-∞` (negative infinity). After softmax, `exp(-∞) = 0`, so the token gets 0 probability and can never be picked. This is how you hard-block tokens without retraining the model.

> **Keyword — Constrained Decoding:** the technique of intercepting logits at generation time and applying structural constraints. The LLM handles semantics; the FSM handles syntax. Together: valid output every time.

---

### Step 9 — Argmax (Pick the Token)

**What happens:** After masking, the token with the highest remaining score is selected. This is **greedy decoding** — always pick the top-1.

```
logits after masking: [..., -∞, 8.7, -∞, 2.1, -∞, ...]
   ↓
argmax → index of 8.7
   ↓
token ID → decoded to text character/subword
   ↓
appended to the prompt → repeat from Step 1
```

> **Keyword — Argmax:** returns the index of the maximum value in a list. `argmax([1.2, 8.7, 3.1]) = 1` (index of 8.7). No randomness — always picks the highest score.

> **Keyword — Greedy Decoding:** a decoding strategy where you always pick the single highest-probability token at each step. Deterministic (same input = same output). Contrast with **sampling** where you draw randomly from the distribution.

---

## 6. After the Logits — Decoding Strategies

You have `[151,936]` raw scores. Now you need to turn that into **one token**. There are multiple ways to do that.

---

### Step 1 — Optional: Temperature Scaling

Before doing anything, you can scale the logits:

```
logits = logits / temperature
```

> **Keyword — Temperature:** a number that controls how confident or random the output is.

| Temperature        | Effect                                              |
| ------------------ | --------------------------------------------------- |
| `< 1.0` (e.g. 0.3) | Sharper — top token wins harder, more deterministic |
| `= 1.0`            | No change — use logits as-is                        |
| `> 1.0` (e.g. 1.5) | Flatter — scores closer together, more random       |

Low temp → model plays it safe. High temp → model gets creative (or weird).

---

### Step 2 — Optional: Softmax

Converts logits into **probabilities** that sum to 1:

```
softmax(x_i) = exp(x_i) / sum(exp(x_j) for all j)

logits:    [-3.2,  0.1,  8.7,  2.1]
softmax → [ 0.00, 0.00, 0.97, 0.02]   ← proper probabilities now
```

> **Keyword — Softmax:** squashes any range of numbers into [0, 1] probabilities that sum to 1. Only needed if you're going to sample — argmax works directly on raw logits.

---

### Step 3 — Pick the Token (Decoding Strategy)

#### Strategy 1 — Greedy (Argmax)

Always pick the token with the **highest score**. No randomness.

```
logits: [-3.2, 0.1, 8.7, 2.1]
argmax → index 2   ← always, every time
```

- Same input = same output always
- Fast and deterministic
- Can get repetitive or stuck in loops
- **What Qwen3 uses in Call Me Maybe**

> **Keyword — Argmax:** returns the index of the maximum value in a list. `argmax([1.2, 8.7, 3.1]) = 1`. No randomness — always picks the highest score.

---

#### Strategy 2 — Sampling

Convert to probabilities via softmax, then **randomly draw** one token based on those probabilities.

```
probabilities: [0.00, 0.00, 0.97, 0.02]
random draw → index 2 (97% of the time)
              index 3 (2% of the time)
```

- Different output each run even with same input
- More creative and varied
- Used in chatbots, creative writing

---

#### Strategy 3 — Top-K Sampling

Before sampling, **keep only the top K tokens** and zero out the rest, then sample from those K.

```
K = 3
all logits:   [-3.2,  0.1,  8.7,  2.1, -1.0, ...]
keep top 3:   [  -∞,  0.1,  8.7,  2.1,   -∞, ...]
softmax + sample → pick from those 3 only
```

> **Keyword — Top-K:** limits the candidate pool to K tokens. Prevents picking very unlikely tokens while still allowing some randomness.

---

#### Strategy 4 — Top-P (Nucleus Sampling)

Keep tokens until their **cumulative probability** reaches P, then sample from those.

```
P = 0.9
sorted probs: [0.60, 0.25, 0.10, 0.03, 0.01, ...]
cumulative:   [0.60, 0.85, 0.95 ← crossed 0.90, stop]
keep top 3 tokens, sample from them
```

> **Keyword — Top-P / Nucleus Sampling:** dynamic version of Top-K. The pool adapts — if one token has 95% probability, only that one is kept. If scores are spread out, more tokens qualify.

---

#### Strategy 5 — Beam Search

Instead of picking one token greedily, keep **B candidates (beams)** at each step and explore multiple paths in parallel, then pick the best full sequence at the end.

```
B = 3 beams:
step 1: ["The",     "A",      "This"]
step 2: ["The cat", "The dog","A cat"]
step 3: ["The cat sat", "The dog ran", "A cat jumped"]
...
pick the beam with the highest total score
```

> **Keyword — Beam Search:** trades speed for quality. Runs the model B times per step — more expensive but produces more globally optimal sequences. Common in translation. Not used in Call Me Maybe — too slow.

---

### The Full Decoding Pipeline

```
Logits [151,936]
        ↓
[optional] Temperature scaling
        ↓
[optional] Top-K or Top-P filtering
        ↓
[optional] Softmax → probabilities
        ↓
Pick strategy:
   Greedy (argmax)  → deterministic, fast         ← Call Me Maybe
   Sampling         → random, creative
   Beam Search      → expensive, high quality
        ↓
Token ID → decoded to text
        ↓
append to prompt → repeat from Step 1
```

---

### What Call Me Maybe Uses

| Step        | Choice              | Why                                            |
| ----------- | ------------------- | ---------------------------------------------- |
| Temperature | none (1.0)          | no scaling needed                              |
| Filtering   | none                | FSM already handles validity                   |
| Strategy    | **Greedy (argmax)** | deterministic, fast, FSM does the constraining |

The FSM intercepts **before** argmax — so by the time argmax runs, all invalid tokens are already `-∞`. Greedy then just picks the best valid token.

---

## 7. What is an FSM?

**Finite State Machine (FSM)** — a system that can only be in **one state at a time**, and transitions between states based on defined rules.

### Simple example — a door:

```
[CLOSED] --unlock--> [OPEN] --close--> [CLOSED]
```

- Only 2 valid states: CLOSED, OPEN
- Only valid transitions defined by rules
- Can't go OPEN → OPEN — that transition doesn't exist

### In Call Me Maybe — JSONTracker FSM:

```
[START] --{--> [INSIDE_OBJECT] --"--> [IN_KEY] --"--> [AFTER_KEY] --:--> [IN_VALUE] --}--> [DONE]
```

At each state, only certain tokens are valid. Everything else gets masked to `-∞`.

| FSM State     | Valid next tokens             | Blocked tokens      |
| ------------- | ----------------------------- | ------------------- |
| START         | `{`                           | everything else     |
| INSIDE_OBJECT | `"` (start key)               | `,` `}` `:` numbers |
| IN_KEY        | any string char               | `{` `[` `:`         |
| AFTER_KEY     | `:`                           | anything else       |
| IN_VALUE      | string / number / bool / null | another `:`         |

> **Keyword — State:** a snapshot of where the FSM currently is. Like a position in a flowchart.

> **Keyword — Transition:** a move from one state to another, triggered by a specific input (a token in this case).

> **Keyword — Masking (FSM context):** blocking all tokens that would cause an invalid transition from the current state.

**TL;DR:** FSM = machine with defined states and transition rules. `JSONTracker` is an FSM that enforces valid JSON grammar at every single generation step.

---

## 8. Why the Distinction Matters for This Project

Classical NLP is **deterministic** — same input, same output, always. This project uses this deliberately: the number and quoted-text extraction heuristics in `decoder.py` are plain string operations, not LLM calls — chosen specifically because they're deterministic and reliable in a way the LLM alone wasn't.

LLMs are **probabilistic** — they output a distribution of scores over possible next tokens. "Just ask the model for JSON" fails a meaningful fraction of the time because there is no guarantee mechanism built into the model itself.

So this project is fundamentally an exercise in taking a **probabilistic tool (LLM)** and forcibly constraining its output into something with the reliability of a **deterministic tool (FSM)**.

> **Constrained decoding is the bridge between those two worlds.**

```
LLM (probabilistic, semantic, powerful)
        +
FSM (deterministic, structural, strict)
        =
valid JSON function call, every time
```

---

## 9. The Determinism Nuance — Small Models

Not all LLMs behave the same at inference time:

|                           | Classical NLP           | Qwen3-0.6B (greedy) | Large LLM (sampled) |
| ------------------------- | ----------------------- | ------------------- | ------------------- |
| Same input → same output? | Always                  | Yes, but...         | Not guaranteed      |
| Why?                      | Fixed rules             | Argmax over logits  | Random sampling     |
| Reliable for JSON?        | Yes (if rule covers it) | Not without FSM     | No                  |

Qwen3-0.6B with greedy decoding is **deterministic in practice** — but for a different reason than NLP rules:

- **NLP rules:** deterministic because the logic is explicit
- **Greedy LLM:** deterministic because randomness was removed — but the underlying output is still a probability distribution; you're just always taking the top-1

Even greedy Qwen3 still hallucinates invalid JSON without the FSM — because the highest-probability token at a given step isn't always structurally valid. That's the entire reason `JSONTracker` exists.
