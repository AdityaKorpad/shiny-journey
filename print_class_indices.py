from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_PATH = "type_classifier_dataset"

datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(
    DATASET_PATH + "/train",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical"
)

print("Class indices:", train_data.class_indices)
