import json
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")
text = '{"regex": "\\d+"}'
ids = model.encode(text)[0].tolist()
print("Encoded IDs:", ids)
for i in ids:
    print(f"{i}: {repr(model.decode([i]))}")
