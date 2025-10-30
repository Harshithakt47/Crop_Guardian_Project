import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import os
import numpy as np
from disease_config import DISEASE_CLASSES, FOLDER_TO_CLASS, PLANT_TYPES

def create_model(num_classes):
    # Use MobileNetV2 as base model
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Add custom layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Freeze the base model layers
    for layer in base_model.layers:
        layer.trainable = False
        
    return model

def train_model(data_dir, plant_type):
    print(f"Processing {plant_type} from directory: {os.path.join(data_dir, plant_type)}")
    print(f"Available subdirectories: {os.listdir(os.path.join(data_dir, plant_type))}")
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    # Create train and validation generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, plant_type),
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, plant_type),
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )

    # Create and compile model
    model = create_model(len(DISEASE_CLASSES[plant_type]))
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Create directory for saved models if it doesn't exist
    os.makedirs('saved_models', exist_ok=True)

    # Train model
    history = model.fit(
        train_generator, 
        epochs = 20,
        validation_data=validation_generator
    )

    # Save model
    model.save(f'saved_models/{plant_type}_model.h5')
    return model, history

def train_all_models(data_dir):
    # Print current working directory and data directory
    print(f"Current working directory: {os.getcwd()}")
    print(f"Data directory: {os.path.abspath(data_dir)}")
    print(f"Available directories: {os.listdir(data_dir)}")

    for plant_type in PLANT_TYPES:
        print(f"\nTraining model for {plant_type}...")
        try:
            model, history = train_model(data_dir, plant_type)
            print(f"Finished training {plant_type} model\n")
        except Exception as e:
            print(f"Error training {plant_type} model: {str(e)}")

if __name__ == "__main__":
    # Use absolute path or relative path from script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(os.path.dirname(script_dir)), 'data')
    train_all_models(data_dir)