from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model("model/crop_model.h5")

IMG_SIZE = 224

def preprocess_image(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        file = request.files["file"]
        image = Image.open(file)
        processed_image = preprocess_image(image)
        pred = model.predict(processed_image)
        class_index = np.argmax(pred)
        classes = ["Healthy", "Disease1", "Disease2"]
        prediction = classes[class_index]
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
