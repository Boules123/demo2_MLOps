import gradio as gr
from transformers import pipeline

# Load a fast pre-trained sentiment analysis model
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

def predict_sentiment(text):
    result = classifier(text)[0]
    return f"Label: {result['label']} | Confidence: {round(result['score'] * 100, 2)}%"

# Assemble the layout block
interface = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=2, placeholder="Type a sentence here..."),
    outputs="text",
    title="MLOps Sentiment Classifier"
)

if __name__ == "__main__":
    interface.launch()
