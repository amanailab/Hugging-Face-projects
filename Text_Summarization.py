from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("📄 3. SUMMARIZATION\n")

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

text = """
Artificial Intelligence is transforming industries like healthcare, finance, and education.
Companies are investing heavily in AI to automate processes and improve efficiency.
"""

input_text = f"summarize: {text}"

inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)

summary = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(summary)