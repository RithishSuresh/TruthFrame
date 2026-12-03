
import tensorflow as tf
from tensorflow.keras import layers, Model

from ml.cnn_model import build_cnn_feature_extractor


def build_cnn_lstm_model(num_frames=10, input_shape=(224, 224, 3)):

    # Input: a sequence of video frames
    video_input = layers.Input(
        shape=(num_frames, *input_shape),
        name="video_frames"
    )

    # Create the CNN feature extractor
    cnn = build_cnn_feature_extractor(input_shape)

    # Extract features from every frame
    x = layers.TimeDistributed(cnn)(video_input)

    # Learn temporal patterns across frames
    x = layers.LSTM(128, name="temporal_analysis")(x)

    # Reduce overfitting
    x = layers.Dropout(0.4)(x)

    # Binary classification output
    output = layers.Dense(
        1,
        activation="sigmoid",
        name="prediction"
    )(x)

    model = Model(
        inputs=video_input,
        outputs=output,
        name="TruthFrame_CNN_LSTM"
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
