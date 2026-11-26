"""Streamlit dashboard for plant-disease classification and Grad-CAM."""

import io
import json
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from config import IMG_SIZE, OUTPUT_DIR
from explain import create_explanation
from model import build_model


SAVED_IMAGES_DIR = OUTPUT_DIR / "saved_images"
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

DISEASE_DESCRIPTIONS = {
    "Apple Scab Leaf": "Apple scab is a fungal disease that can cause dark, scabby spots on leaves and fruit.",
    "Apple rust leaf": "Apple rust diseases can cause orange or rust-colored spots on leaves.",
    "Bell_pepper leaf spot": "Leaf spot diseases can cause small, dark lesions that may expand or merge.",
    "Corn Gray leaf spot": "Gray leaf spot is a fungal disease that often produces long, rectangular lesions on corn leaves.",
    "Corn leaf blight": "This class represents corn leaf-blight symptoms; several blights can cause lesions and leaf damage.",
    "Corn rust leaf": "Corn rust commonly appears as raised, orange-brown pustules on leaves.",
    "Potato leaf early blight": "Early blight often causes brown lesions with concentric rings, usually on older leaves.",
    "Potato leaf late blight": "Late blight can cause rapidly spreading, dark, water-soaked lesions on leaves.",
    "Squash Powdery mildew leaf": "Powdery mildew often appears as pale, powder-like patches on leaf surfaces.",
    "Tomato Early blight leaf": "Early blight often causes dark, target-like spots and yellowing on older tomato leaves.",
    "Tomato Septoria leaf spot": "Septoria leaf spot commonly causes small, round spots with pale centers and dark edges.",
    "Tomato leaf bacterial spot": "Bacterial spot can cause small, dark, sometimes raised lesions on leaves and fruit.",
    "Tomato leaf late blight": "Late blight can produce irregular, water-soaked lesions that darken and spread quickly.",
    "Tomato leaf mosaic virus": "Mosaic viruses can cause mottled leaf coloring and variable leaf distortion.",
    "Tomato leaf yellow virus": "Viral yellowing diseases may cause leaf yellowing, curling, or stunted growth.",
    "Tomato mold leaf": "Leaf mold commonly causes pale patches above and olive or gray fungal growth beneath leaves.",
    "grape leaf black rot": "Grape black rot can cause brown leaf lesions with dark borders and small black fruiting bodies.",
}


@st.cache_resource
def load_model(checkpoint_path: str, device_name: str):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device_name,
        weights_only=False,
    )
    class_names = checkpoint["class_names"]
    model = build_model(
        len(class_names),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.3),
    ).to(device_name)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names, checkpoint.get("img_size", IMG_SIZE)


@st.cache_data(show_spinner=False)
def analyze_image(image_bytes: bytes, checkpoint_path: str, device_name: str):
    model, class_names, image_size = load_model(checkpoint_path, device_name)
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    predicted_class, probabilities, cam = create_explanation(
        model,
        image,
        image_size=image_size,
    )
    return predicted_class, probabilities.tolist(), cam, class_names


def save_image(image_bytes: bytes, original_name: str) -> Path:
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Only JPG, JPEG, and PNG images can be saved.")
    SAVED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    destination = SAVED_IMAGES_DIR / f"leaf_{uuid.uuid4().hex}{extension}"
    destination.write_bytes(image_bytes)
    return destination


def describe_class(class_name: str) -> str:
    return DISEASE_DESCRIPTIONS.get(
        class_name,
        "This class is labeled as a crop leaf without a specific disease name. "
        "The prediction does not confirm that the plant is disease-free.",
    )


st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
)
st.markdown(
    """
    <style>
    :root {
        --leaf: #176b4d;
        --leaf-dark: #104c38;
        --mint: #e8f4ec;
        --ink: #19362b;
        --muted: #64766d;
    }
    .stApp { background: #f5f8f4; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245, 248, 244, 0.92); }
    .block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        border: 1px solid #d5e7db;
        border-radius: 22px;
        background: linear-gradient(120deg, #e6f4e9 0%, #f8fbf6 70%, #e8f3ee 100%);
    }
    .hero-kicker {
        color: var(--leaf);
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .hero h1 { color: var(--leaf-dark); margin: 0.45rem 0 0.35rem; }
    .hero p { color: var(--muted); font-size: 1.05rem; margin: 0; }
    [data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid #dce9df;
        border-radius: 16px;
        background: #ffffff;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--leaf-dark); }
    div[data-testid="stFileUploader"] {
        padding: 0.35rem;
        border: 1px dashed #9abda7;
        border-radius: 16px;
        background: #fbfdfb;
    }
    </style>
    <div class="hero">
      <div class="hero-kicker">Plant health · AI-assisted screening</div>
      <h1>Plant Disease Detection</h1>
      <p>Upload a leaf photo or choose one saved on this computer to explore the model's prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

checkpoint_path = OUTPUT_DIR / "best_model.pt"
if not checkpoint_path.is_file():
    st.error(f"Checkpoint not found at {checkpoint_path}. Train the model with `python train.py` first.")
    st.stop()

metrics_path = OUTPUT_DIR / "metrics.json"
test_metrics = None
if not metrics_path.is_file():
    st.info("Run `python evaluate.py` to calculate test-set metrics.")
else:
    try:
        with metrics_path.open("r", encoding="utf-8") as file:
            test_metrics = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Could not read test metrics from {metrics_path}: {error}")

if test_metrics is not None:
    if test_metrics.get("checkpoint_mtime_ns") != checkpoint_path.stat().st_mtime_ns:
        st.info("Test metrics are out of date. Run `python evaluate.py` again.")
    else:
        st.subheader("Test-set evaluation")
        metric_columns = st.columns(4)
        metric_columns[0].metric("Test accuracy", f"{test_metrics['accuracy']:.1%}")
        metric_columns[1].metric(
            "Macro precision",
            f"{test_metrics['macro_precision']:.1%}",
        )
        metric_columns[2].metric(
            "Macro recall",
            f"{test_metrics['macro_recall']:.1%}",
        )
        metric_columns[3].metric("Macro F1", f"{test_metrics['macro_f1']:.1%}")
        st.caption(
            f"Macro averages across {len(test_metrics['class_names'])} classes; "
            f"held-out test set: {test_metrics['test_samples']:,} images."
        )

input_column, result_column = st.columns([0.9, 1.1], gap="large")
image_bytes = None
image_name = None

with input_column:
    st.subheader("1. Choose a leaf image")
    image_source = st.radio(
        "Image source",
        ("Upload image", "Saved gallery"),
        horizontal=True,
        label_visibility="collapsed",
    )

    if image_source == "Upload image":
        uploaded_file = st.file_uploader(
            "Drop a leaf photo here or browse your files",
            type=("jpg", "jpeg", "png"),
            help="Supported formats: JPG, JPEG, and PNG.",
        )
        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            image_name = uploaded_file.name
            if st.button("Save image to gallery", type="secondary"):
                try:
                    saved_path = save_image(image_bytes, uploaded_file.name)
                    st.success(f"Saved to your local gallery as {saved_path.name}.")
                except (OSError, ValueError) as error:
                    st.error(f"Could not save this image: {error}")
    else:
        saved_images = (
            sorted(
                path
                for path in SAVED_IMAGES_DIR.iterdir()
                if path.is_file() and path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
            )
            if SAVED_IMAGES_DIR.is_dir()
            else []
        )
        if not saved_images:
            st.info("Your gallery is empty. Upload an image and save it to use it here next time.")
        else:
            selected_name = st.selectbox(
                "Choose a saved image",
                options=[path.name for path in saved_images],
            )
            selected_path = SAVED_IMAGES_DIR / selected_name
            image_bytes = selected_path.read_bytes()
            image_name = selected_path.name

    if image_bytes is not None:
        try:
            with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
                preview_image = uploaded_image.convert("RGB")
            st.image(
                preview_image,
                caption=image_name,
                width="stretch",
            )
        except (OSError, ValueError) as error:
            st.error(f"Could not open this image: {error}")
            image_bytes = None
    st.caption("Saved gallery images stay in `outputs/saved_images` on this computer.")

if image_bytes is not None:
    with result_column:
        st.subheader("2. Prediction and visual explanation")
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            with st.spinner("Analyzing the leaf image..."):
                predicted_class, probability_values, cam, class_names = analyze_image(
                    image_bytes,
                    str(checkpoint_path),
                    device_name,
                )
            probabilities = torch.tensor(probability_values)
            confidence = float(probabilities[predicted_class])
            predicted_name = class_names[predicted_class].replace("_", " ")

            st.markdown("#### Most likely class")
            metric_column, label_column = st.columns([0.8, 1.5], vertical_alignment="center")
            metric_column.metric("Model confidence", f"{confidence:.1%}")
            label_column.markdown(f"### {predicted_name}")
            st.write(describe_class(class_names[predicted_class]))

            top_probabilities, top_indices = probabilities.topk(min(3, len(class_names)))
            chart_data = pd.DataFrame(
                {
                    "Class": [
                        class_names[index].replace("_", " ")
                        for index in top_indices.tolist()
                    ],
                    "Probability": top_probabilities.tolist(),
                }
            ).set_index("Class")
            st.markdown("#### Top predictions")
            st.bar_chart(chart_data, y="Probability", height=210)

            st.markdown("#### Grad-CAM explanation")
            st.caption(
                "The heatmap highlights image regions that influenced the selected prediction. "
                "It is a visual aid, not proof of the model's reasoning."
            )
            figure, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].imshow(preview_image)
            axes[0].set_title("Original leaf")
            axes[1].imshow(preview_image)
            axes[1].imshow(cam, cmap="jet", alpha=0.42, vmin=0, vmax=1)
            axes[1].set_title("Grad-CAM overlay")
            for axis in axes:
                axis.axis("off")
            figure.tight_layout()
            st.pyplot(figure, width="stretch")
            plt.close(figure)
        except (OSError, RuntimeError, KeyError, ValueError) as error:
            st.error(f"Could not process this image: {error}")
else:
    with result_column:
        st.subheader("2. Your results will appear here")
        st.markdown(
            """
            <div style="padding: 2rem; border: 1px solid #dce9df; border-radius: 18px;
                        background: #ffffff; color: #64766d;">
              Choose a leaf photo to see the predicted class, confidence, top alternatives,
              and a Grad-CAM overlay.
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
st.warning(
    "For educational use only. Predictions can be wrong and are not a substitute "
    "for professional diagnosis or agricultural advice."
)
