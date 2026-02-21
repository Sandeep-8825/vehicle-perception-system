import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model("vehicle_classifier.keras")

# Class labels (IMPORTANT: order must match training)
class_names = ['auto_rickshaws', 'bikes', 'cars', 'motorcycles']

# Load and preprocess image
img_path = "test_images/download.jpg"  # put any vehicle image here
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array)
predicted_class = class_names[np.argmax(predictions)]

print("Predicted Class:", predicted_class)
print("Confidence:", np.max(predictions))
