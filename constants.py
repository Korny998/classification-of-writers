import os


# Root project directory
PROJECT_DIR: str = os.path.dirname(__file__)

# List of authors (target classes for classification)
CLASS_LIST: list = [
    'Dostoevsky', 'Tolstoy', 'Turgenev', 'Chekhov',
    'Lermontov', 'Blok', 'Pushkin', 'Gogol',
    'Gorky', 'Herzen', 'Bryusov', 'Nekrasov'
]

# Tokenizer parameters
NUM_WORDS: int = 10000
FILTERS: str = '!"#$%&()*+,-–—./…:;<=>?@[\\]^_`{|}~«»\t\n\xa0\ufeff'

# Sequence window parameters
WIN_SIZE: int = 1000
WIN_STEP: int = 10

# Dataset balancing parameter
MIN_LEN_RATIO: float = 0.6

# Model training hyperparameters
EPOCHS: int = 30
BATCH_SIZE: int = 120
VALIDATION_SPLIT: float = 0.1
