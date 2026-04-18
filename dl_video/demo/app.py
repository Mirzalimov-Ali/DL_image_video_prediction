import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/predict"

def predict(video_path):
    with open(video_path, "rb") as f:
        response = requests.post(API_URL, files={"file": f})

    return response.json()

demo = gr.Interface(
    fn=predict,
    inputs=gr.Video(),
    outputs=gr.Label(),
    title="Video Classifier",
    description="Upload video: airplane / ship / truck"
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