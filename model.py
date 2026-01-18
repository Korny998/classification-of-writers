from keras import layers, models

from constants import NUM_WORDS, WIN_SIZE
from dataset import class_list_balance


def model_bow():
    """Build a Bag-of-Words (BOW) classification model."""
    return models.Sequential([
        layers.Dense(
            200,
            input_dim=NUM_WORDS,
            activation='relu'
        ),

        layers.Dropout(0.25),

        layers.BatchNormalization(),

        layers.Dense(
            len(class_list_balance),
            activation='softmax'
        )
    ])


def model_embedding():
    """Build an embedding-based classification model."""
    return models.Sequential([
        layers.Embedding(
            input_dim=NUM_WORDS,
            output_dim=200,
            input_length=WIN_SIZE
        ),

        layers.Flatten(),

        layers.Dense(
            200,
            activation='relu'
        ),

        layers.Dense(
            len(class_list_balance),
            activation='softmax'
        )
    ])


def model_embedding_reg():
    """
    Build a regularized embedding model with
    SpatialDropout1D and BatchNormalization.
    """
    return models.Sequential([
        layers.Embedding(
            input_dim=NUM_WORDS,
            output_dim=200,
            input_length=WIN_SIZE
        ),

        layers.SpatialDropout1D(0.2),

        layers.Flatten(),

        layers.BatchNormalization(),

        layers.Dense(
            200,
            activation='relu'
        ),

        layers.Dropout(0.2),

        layers.BatchNormalization(),

        layers.Dense(
            len(class_list_balance),
            activation='softmax'
        )
    ])
