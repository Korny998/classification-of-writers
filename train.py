from keras.optimizers import Adam
from keras.losses import CategoricalCrossentropy

from constants import (
    BATCH_SIZE, EPOCHS, VALIDATION_SPLIT
)
from dataset import (
    class_list_balance,
    x_train, x_test,
    y_test, y_train,
    x_test_bow, x_train_bow
)
from graphs_example import show_confusion_matrix
from model import (
    model_bow, model_embedding, model_embedding_reg
)


def train_bow():
    """Train the Bag-of-Words model."""
    model = model_bow()

    model.compile(
        optimizer=Adam(),
        loss=CategoricalCrossentropy(),
        metrics=['accuracy']
    )

    history_bow = model.fit(
        x_train_bow,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT
    )

    return model, history_bow


def train_embedding():
    """Train the embedding-based model."""
    model = model_embedding()

    model.compile(
        optimizer=Adam(),
        loss=CategoricalCrossentropy(),
        metrics=['accuracy']
    )

    history_embedding = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT
    )

    return model, history_embedding


def train_embedding_reg():
    """Train the regularized embedding model."""
    model = model_embedding_reg()

    model.compile(
        optimizer=Adam(),
        loss=CategoricalCrossentropy(),
        metrics=['accuracy']
    )

    history_embedding_reg = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT
    )

    return model, history_embedding_reg


if __name__ == '__main__':
    # Train and evaluate Bag-of-Words model
    bow_model, history_bow = train_bow()
    y_pred_bow = bow_model.predict(x_test_bow)
    show_confusion_matrix(y_test, y_pred_bow, class_list_balance)

    # Train and evaluate embedding model
    emb_model, history_embedding = train_embedding()
    y_pred_embedding = emb_model.predict(x_test)
    show_confusion_matrix(y_test, y_pred_embedding, class_list_balance)

    # Train and evaluate regularized embedding model
    emb_reg_model, history_embedding_reg = train_embedding_reg()
    y_pred_embedding_reg = emb_reg_model.predict(x_test)
    show_confusion_matrix(y_test, y_pred_embedding_reg, class_list_balance)
