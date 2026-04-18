import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/predict"


def predict(image):
    image.save("temp.jpg")

    with open("temp.jpg", "rb") as f:
        response = requests.post(API_URL, files={"file": f})

    return response.json()


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Image Classifier",
    description="Upload image: airplane / ship / truck"
)

if __name__ == "__main__":
    demo.launch(
        css="""
        .gradio-container {
            max-width: 1200px !important;
            min-width: 1200px !important;
            margin: auto !important;
        }

        footer {
            display: none !important;
        }
        """
    )