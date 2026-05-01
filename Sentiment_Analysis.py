from transformers import pipeline

print("😊 2. SENTIMENT ANALYSIS\n")

classifier = pipeline("sentiment-analysis")

texts = [
    "This course is amazing!",
    "I hate slow internet",
    "The movie was okay, not great"
]

results = classifier(texts)

for text, result in zip(texts, results):
    print(f"Text: {text}")
    print(f"Sentiment: {result['label']}, Score: {round(result['score'], 2)}")
    print("-"*40)