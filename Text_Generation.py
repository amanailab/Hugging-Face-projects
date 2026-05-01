from transformers import pipeline

print("🔥 1. TEXT GENERATION (GPT2)\n")

generator = pipeline("text-generation", model="gpt2")

prompts = [
    "AI will change the world because",
    "In the future, humans will",
    "The secret to success is"
]

for p in prompts:
    result = generator(p, max_new_tokens=30)
    
    print(f"Prompt: {p}")
    print(f"Generated: {result[0]['generated_text']}")
    print("-"*50)