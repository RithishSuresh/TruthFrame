
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_cnn_feature_extractor(input_shape=(224, 224, 3)):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)

    x = tf.keras.applications.mobilenet_v2.preprocess_input(
        inputs * 255.0
    )

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    model = Model(inputs, x, name="cnn_feature_extractor")

    return model
