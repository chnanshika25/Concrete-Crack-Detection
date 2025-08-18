import streamlit as st
import numpy as np
from PIL import Image
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av

model = load_model("vgg16_crack_model.keras", compile=False)

IMG_SIZE = 224

def predict_image(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array)[0][0]
    return "Crack Detected" if pred > 0.5 else "No Crack Detected"

st.set_page_config(page_title="Concrete Crack Detector", layout="centered")
st.title("🧱 Concrete Crack Detection")
st.markdown("Detect cracks in concrete using AI (Upload or Webcam)")

tab1, tab2 = st.tabs(["📤 Image Upload", "📷 Live Camera"])

with tab1:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded Image", use_column_width=True)
        result = predict_image(img)
        st.subheader("Prediction:")
        if "No Crack" in result:
            st.success(result)
        else:
            st.error(result)


with tab2:
    st.info("Click the button to capture webcam image for prediction.")

    capture_btn = st.button("📸 Capture from Webcam")

    if capture_btn:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("Could not access the webcam.")
        else:
            ret, frame = cap.read()
            cap.release()

            if not ret:
                st.error("Failed to capture image from webcam.")
            else:
            
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)

                st.image(img_pil, caption="Captured from Webcam", use_column_width=True)

                result = predict_image(img_pil)
                st.subheader("Prediction:")
                if "No Crack" in result:
                    st.success(result)
                else:
                    st.error(result)


