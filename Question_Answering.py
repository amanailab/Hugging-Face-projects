from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print("🤖 4. QUESTION ANSWERING (T5)\n")

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

context = "Hugging Face builds NLP tools and models."

questions = [
    "What does Hugging Face build?",
    "Is Hugging Face a food company?"
]

for q in questions:
    input_text = f"question: {q} context: {context}"
    
    inputs = tokenizer(input_text, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=50)
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"Q: {q}")
    print(f"A: {answer}")
    print("-"*40)

print("\n" + "="*50 + "\n")

print("✅ All tasks executed successfully!")