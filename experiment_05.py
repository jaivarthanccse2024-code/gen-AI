# Experiment 5: Sentiment Analysis And Document Classification Using Foundation Models

from transformers import pipeline

# 1. Sentiment Analysis
sentiment_analyzer = pipeline("sentiment-analysis")

reviews = [
    "The new smartphone has an amazing camera and battery life!",
    "The delivery was late and the packaging was damaged."
]

for review in reviews:
    result = sentiment_analyzer(review)[0]
    print(f"Review: {review}\n -> {result['label']} ({round(result['score'], 3)})\n")

# 2. Document Classification (Zero-Shot)
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

document = "The central bank raised interest rates to control rising inflation."
candidate_labels = ["Politics", "Economy", "Sports", "Technology"]

classification = classifier(document, candidate_labels)

print("Document:", document)
for label, score in zip(classification["labels"], classification["scores"]):
    print(f" {label}: {round(score, 3)}")

"""
--- SAMPLE OUTPUT ---
Review: The new smartphone has an amazing camera and battery life!
 -> POSITIVE (0.999)

Review: The delivery was late and the packaging was damaged.
 -> NEGATIVE (0.998)

Document: The central bank raised interest rates to control rising inflation.
 Economy: 0.94
 Politics: 0.04
 Technology: 0.01
 Sports: 0.01
"""
