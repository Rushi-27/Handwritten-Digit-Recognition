import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
import cv2

# load_model

model = tf.keras.models.load_model("digit_model.h5")

st.title("Handwritten Digit Recognition")
st.write("Draw a digit (0-9) and let the model predict it!")

# Canvas
canvas = st_canvas(
    fill_color = 'black',
    stroke_width = 15,
    stroke_color = 'white',
    background_color = 'black',
    height = 280,
    width = 280,
    drawing_mode = 'freedraw',
    key = 'canvas',
)

# Predict button
if st.button("Predict"):
    if canvas.image_data is not None:
        img = canvas.image_data

        # Convert to grayscale
        img = img[:, :, 0]
        img = (img * 255).astype(np.uint8)

        # Blur to reduce stroke thickness
        img = cv2.GaussianBlur(img, (5, 5), 0)

        # Threshold
        img = cv2.adaptiveThreshold(
              img,
               255,
               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
               cv2.THRESH_BINARY,
               11,
               2
            )
        
        # Invert colors (MNIST style)
        img = 255 - img


        # Get bounding box
        coords = np.column_stack(np.where(img > 0))
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        img = img[y0:y1+1, x0:x1+1]


        # Resize digit to 20x20
        img = cv2.resize(img, (20, 20))

        # Create blank 28x28 and center using center-of-mass
        canvas_img = np.zeros((28, 28), dtype=np.uint8)
        canvas_img[4:24, 4:24] = img

        # Normalize
        img = canvas_img / 255.0
        img = img.reshape(1, 28, 28, 1)

        prediction = model.predict(img)
        st.success(f"Predicted Digit: {np.argmax(prediction)}")

        # Debug view (VERY IMPORTANT)
        st.image(canvas_img, caption="Processed Image (Model Input)", width=150)