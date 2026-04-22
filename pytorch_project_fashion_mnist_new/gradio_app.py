import os
import time
import torch
import torch.nn as nn
import pandas as pd
import gradio as gr
from PIL import Image

BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, "dataset", "fmnist_small.csv")
ANN_MODEL_PATH = os.path.join(BASE_DIR, "pt_file", "ann_model.pt")
OPTIMIZED_ANN_MODEL_PATH = os.path.join(BASE_DIR, "pt_file", "ann_optimised_model (1).pt")
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


class BasicANN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.model(x)


class OptimizedANN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.model(x)


def row_to_image_and_tensor(row):
    label = int(row.iloc[0])
    pixels = row.iloc[1:].to_numpy(dtype="uint8")
    image = Image.fromarray(pixels.reshape(28, 28), mode="L")
    tensor = torch.tensor(pixels, dtype=torch.float32).div(255.0).unsqueeze(0)
    return label, image, tensor


def load_class_samples():
    class_samples = []

    for class_index, class_name in enumerate(CLASS_NAMES):
        row = dataset_df[dataset_df.iloc[:, 0] == class_index].sample(n=1).iloc[0]
        label, image, tensor = row_to_image_and_tensor(row)
        class_samples.append(
            {
                "label": label,
                "class_name": class_name,
                "image": image,
                "tensor": tensor,
                "gallery_caption": f"{class_index}: {class_name}",
            }
        )

    return class_samples


def load_model(model_class, model_path):
    model = model_class(784)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def run_inference(model, tensor):
    start_time = time.perf_counter()
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
    inference_time_ms = (time.perf_counter() - start_time) * 1000

    top_probs, top_indices = torch.topk(probabilities, k=3, dim=1)
    predicted_index = int(top_indices[0, 0].item())
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(top_probs[0, 0].item()) * 100
    top_3_predictions = [
        f"{CLASS_NAMES[int(index.item())]}: {float(prob.item()) * 100:.2f}%"
        for prob, index in zip(top_probs[0], top_indices[0])
    ]

    return predicted_class, confidence, top_3_predictions, inference_time_ms


def format_model_result(model, tensor):
    predicted_class, confidence, top_3_predictions, inference_time_ms = run_inference(model, tensor)
    top_3_text = "\n".join(f"{rank}. {prediction}" for rank, prediction in enumerate(top_3_predictions, start=1))
    return predicted_class, f"{confidence:.2f}%", top_3_text, f"{inference_time_ms:.2f} ms"


dataset_df = pd.read_csv(CSV_PATH)
ann_model = load_model(BasicANN, ANN_MODEL_PATH)
optimized_ann_model = load_model(OptimizedANN, OPTIMIZED_ANN_MODEL_PATH)


def format_prediction_result(sample_index, current_samples):
    sample = current_samples[sample_index]
    true_class = f'{sample["class_name"]} ({sample["label"]})'
    ann_result = format_model_result(ann_model, sample["tensor"])
    optimized_ann_result = format_model_result(optimized_ann_model, sample["tensor"])
    return (
        sample["image"],
        true_class,
        *ann_result,
        *optimized_ann_result,
    )


def build_gallery_items(current_samples):
    return [(sample["image"], sample["gallery_caption"]) for sample in current_samples]


def initialize_session():
    current_samples = load_class_samples()
    return current_samples, gr.Gallery(value=build_gallery_items(current_samples), selected_index=0), *format_prediction_result(
        0, current_samples
    )


def on_gallery_select(current_samples, evt: gr.SelectData):
    return format_prediction_result(evt.index, current_samples)

with gr.Blocks() as demo:
    gr.Markdown("# ANN Fashion MNIST Classification")
    gr.Markdown(
        "Select one sample image from the 10 Fashion-MNIST classes and the app will run inference for that choice. Each page refresh loads a new random example for every class."
    )

    session_samples = gr.State()

    gallery = gr.Gallery(
        value=[],
        label="Choose one class sample",
        columns=5,
        rows=2,
        allow_preview=False,
        interactive=True,
        height="auto",
    )

    with gr.Row():
        selected_image = gr.Image(label="Selected image", interactive=False)
        with gr.Column():
            true_label_text = gr.Textbox(label="True class", interactive=False)
        with gr.Column():
            gr.Markdown("### ANN Results")
            ann_predicted_class_text = gr.Textbox(
                label="Predicted class",
                interactive=False,
            )
            ann_confidence_text = gr.Textbox(label="Confidence", interactive=False)
            ann_top_3_text = gr.Textbox(
                label="Top-3 predictions",
                lines=3,
                interactive=False,
            )
            ann_inference_time_text = gr.Textbox(
                label="Inference time",
                interactive=False,
            )
        with gr.Column():
            gr.Markdown("### Optimized ANN Results")
            optimized_predicted_class_text = gr.Textbox(
                label="Predicted class",
                interactive=False,
            )
            optimized_confidence_text = gr.Textbox(label="Confidence", interactive=False)
            optimized_top_3_text = gr.Textbox(
                label="Top-3 predictions",
                lines=3,
                interactive=False,
            )
            optimized_inference_time_text = gr.Textbox(
                label="Inference time",
                interactive=False,
            )

    demo.load(
        fn=initialize_session,
        outputs=[
            session_samples,
            gallery,
            selected_image,
            true_label_text,
            ann_predicted_class_text,
            ann_confidence_text,
            ann_top_3_text,
            ann_inference_time_text,
            optimized_predicted_class_text,
            optimized_confidence_text,
            optimized_top_3_text,
            optimized_inference_time_text,
        ],
    )

    gallery.select(
        fn=on_gallery_select,
        inputs=[session_samples],
        outputs=[
            selected_image,
            true_label_text,
            ann_predicted_class_text,
            ann_confidence_text,
            ann_top_3_text,
            ann_inference_time_text,
            optimized_predicted_class_text,
            optimized_confidence_text,
            optimized_top_3_text,
            optimized_inference_time_text,
        ],
    )

    gr.Markdown(
        "This app loads both `ann_model.pt` and `ann_optimised_model.pt`, picks one grayscale 28x28 sample for each Fashion-MNIST class from `dataset/fmnist_small.csv`, and compares both models on the sample you select."
    )

if __name__ == "__main__":
    demo.launch()
