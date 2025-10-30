import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

class ImageProcessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size

    def preprocess_image(self, image_path):
        """
        Preprocess image for model prediction
        """
        # Read image
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize
        img = cv2.resize(img, self.target_size)
        
        # Normalize
        img = img.astype(np.float32) / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img

    def apply_data_augmentation(self, image):
        """
        Apply data augmentation for training
        """
        augmented = tf.keras.Sequential([
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.2),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomBrightness(0.2),
            tf.keras.layers.RandomContrast(0.2),
        ])(image)
        
        return augmented

    def load_and_preprocess_file(self, image_file):
        """
        Process uploaded file directly from request
        """
        # Convert file to PIL Image
        image = Image.open(image_file)
        image = image.convert('RGB')
        image = image.resize(self.target_size)
        
        # Convert to numpy array
        img_array = np.array(image)
        img_array = img_array.astype(np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array