from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

class_names = [
    "Atopic Dermatitis Photos",
    "Cellulitis Impetigo and other Bacterial",
    "Eczema Photos ",
    "Herpes HPV and other STDs Photos ",
    "Melanoma Skin Cancer Nevi and Moles ",
    "Psoriasis pictures Lichen Planus",
    "Seborrheic Keratoses and other Benign T... ",
    "Tinea Ringworm Candidiasis and other F... ",
    "Vasculitis Photos "
]

model = load_model("skin_cnn_model_full.h5")  # or .keras if you saved it that way
img_path = "C:\\Users\\varsh\\OneDrive\\Desktop\\Downloads\\project\\skin_dataset\\Eczema Photos\\stasis-dermatitis-15.jpg"
 # path to test image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
predicted_index = np.argmax(prediction)
confidence = np.max(prediction)

print(f"Predicted: {class_names[predicted_index]} (Confidence: {confidence:.2f})")
