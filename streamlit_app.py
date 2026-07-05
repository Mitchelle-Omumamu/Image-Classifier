import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("flower_classifier.h5")

# Replace these with your dataset classes
class_names = [
    "Daisy",
    "Dandelion",
    "Rose",
    "Sunflower",
    "Tulip"
]

st.title("Flower Image Classification App")

st.write("Upload a flower image and the model will classify it.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Resize image
    image = image.resize((224,224))

    img = np.array(image)

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)

    predicted_class = class_names[np.argmax(prediction)]

    confidence = np.max(prediction)

    st.success(f"Prediction: {predicted_class}")

    st.write(f"Confidence: {confidence:.2%}")

    st.subheader("Prediction Probabilities")

    st.bar_chart(prediction[0])

