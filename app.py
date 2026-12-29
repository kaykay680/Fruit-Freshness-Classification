
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json
import time

from pathlib import Path
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Fruit Freshness Classifier",
    page_icon="🍎",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "class_names.json") as f:
    class_names = json.load(f)

with open(BASE_DIR / "model_metadata.json") as f:
    metadata = json.load(f)

HEIGHT = metadata["image_height"]
WIDTH = metadata["image_width"]

display_names = {
    "freshapples": "Fresh Apple",
    "freshbanana": "Fresh Banana",
    "freshoranges": "Fresh Orange",
    "rottenapples": "Rotten Apple",
    "rottenbanana": "Rotten Banana",
    "rottenoranges": "Rotten Orange"
}


@st.cache_resource
def load_model():

    local_model = BASE_DIR / metadata["model_filename"]

    if local_model.exists():
        model_path = str(local_model)
    else:
        model_path = tf.keras.utils.get_file(
            fname=metadata["model_filename"],
            origin=metadata["model_url"]
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Warm up the model
    model(
        np.zeros((1, HEIGHT, WIDTH, 3), dtype=np.float32),
        training=False
    )

    return model


st.title("🍎 Fruit Freshness Classification")

st.write(
    "Upload a fruit image to classify it as fresh or rotten "
    "using a trained deep learning model."
)

with st.sidebar:

    st.header("Model Information")

    st.write("Selected model:")
    st.success(metadata["model_name"])

    st.metric(
        "Test Accuracy",
        f"{metadata['test_accuracy'] * 100:.2f}%"
    )

    st.metric(
        "Macro F1-score",
        f"{metadata['macro_f1']:.4f}"
    )

    st.write("Input size:", f"{WIDTH} × {HEIGHT}")

    st.write("Supported fruits:")
    st.write("- Apple")
    st.write("- Banana")
    st.write("- Orange")


uploaded_file = st.file_uploader(
    "Upload a fruit image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    try:
        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")
    except Exception:
        st.error("Unable to read the uploaded image.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    if st.button("Classify Fruit", type="primary"):

        try:
            with st.spinner("Loading model and analysing image..."):
                model = load_model()

                resized_image = image.resize(
                    (WIDTH, HEIGHT),
                    Image.Resampling.BILINEAR
                )

                input_array = np.asarray(
                    resized_image,
                    dtype=np.float32
                )

                input_array = np.expand_dims(
                    input_array,
                    axis=0
                )

                start = time.perf_counter()

                probabilities = model(
                    input_array,
                    training=False
                ).numpy()[0]

                end = time.perf_counter()

        except Exception as e:
            st.error(f"Model inference failed: {e}")
            st.stop()

        predicted_index = int(np.argmax(probabilities))

        predicted_class = class_names[predicted_index]

        confidence = float(
            probabilities[predicted_index]
        ) * 100

        inference_time = (end - start) * 1000

        result_name = display_names.get(
            predicted_class,
            predicted_class
        )

        with col2:

            st.subheader("Prediction Results")

            if predicted_class.startswith("fresh"):
                st.success(result_name)
            else:
                st.error(result_name)

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

            st.metric(
                "Inference Time",
                f"{inference_time:.2f} ms"
            )

            if confidence < 70:
                st.warning(
                    "Low model confidence. Try using a clearer image."
                )

        st.subheader("Classification Probabilities")

        probability_df = pd.DataFrame({
            "Class": [
                display_names.get(name, name)
                for name in class_names
            ],
            "Probability (%)": probabilities * 100
        })

        st.bar_chart(
            probability_df.set_index("Class")
        )

        st.dataframe(
            probability_df.round(2),
            hide_index=True,
            use_container_width=True
        )

else:
    st.info("Please upload a fruit image to begin.")

st.divider()

st.caption(
    "Academic deep learning project. "
    "Predictions are limited to six trained categories "
    "and do not guarantee food safety."
)
