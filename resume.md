# §0 — Foundations: What an LLM Actually Is

Study notes covering the base concepts before diving into tokenization,
logits, and constrained decoding.

## 1. What a neural network is (the base layer)

A neural network is a stack of layers of numbers connected by weighted
connections. Running it means multiplying inputs by weights and adding
them up, layer after layer, until you get an output. That's it — pure
math, nothing mystical. This is the **general category**.

## 2. What a transformer is (a specific type of neural network)

A transformer is one specific architecture of neural network — the one
all modern LLMs (GPT, Qwen, Llama, Claude, etc.) are built on.

> Neural network = the category.
> Transformer = the specific design inside that category.

Not two separate things, not interchangeable names.

## 3. What an LLM specifically is (the one job)

An LLM is a neural network trained to do exactly one job: given a
sequence of tokens, predict the probability of what token comes next.

Everything an LLM appears to do — chatting, writing code, producing
structured JSON — is that same single action, repeated in a loop:

```
predict next token → append it → predict the next one → repeat
```

There is no internal "chat mode" vs. "code mode" vs. "JSON mode." It's
one mechanism, reused every time.

## 4. Training vs. using a model (weights)

|                                    | What happens to the weights                                                                                                                                                              |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Training**                       | The model generates a guess, compares it to the real next word, and adjusts its weights so the correct word becomes more likely next time. Happens once, ahead of time, on massive text. |
| **Using** an already-trained model | Weights stay completely frozen. Only the input tokens and generated tokens change — the model itself never changes.                                                                      |

Every call to `get_logits_from_input_ids` in this project is the
**using** case — the model is frozen, you're only ever reading its
predictions.

## 5. Why numbers, not raw text

A neural network can only do math — multiply and add. Letters aren't
numbers, so a neural network literally cannot operate on `"hello"` as
text. Before any model processing can happen — before attention, before
anything — the text has to be converted into numbers first.

That conversion step is **tokenization**.

## 6. Why this matters for the actual project

- Every call to `get_logits_from_input_ids` uses a frozen, pre-trained
  model — nothing is ever trained during this project, only read from.
- **Constrained decoding** (the core of this project) doesn't change the
  model or give it a special mode. It works entirely from the outside,
  by restricting which tokens are _allowed_ at each step of that same
  predict-next-token loop.
- The "numbers, not text" fact is exactly why the SDK provides
  `encode`/`decode` and a vocab file — that text ↔ number translation
  layer is required before any of the rest of the pipeline can run.
