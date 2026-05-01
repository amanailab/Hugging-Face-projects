from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("🌍 5. TRANSLATION (English → French)\n")

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

text = "Artificial Intelligence is transforming the world"

input_text = f"translate English to French: {text}"

inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)

translation = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Original:", text)
print("Translated:", translation)