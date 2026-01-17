import io
import os
import zipfile

import glob
import numpy as np
import requests
from tensorflow.keras.preprocessing.text import Tokenizer

from constants import CLASS_LIST, FILTERS, NUM_WORDS


url: str = 'https://storage.yandexcloud.net/academy.ai/russian_literature.zip'

request = requests.get(url, timeout=30)
request.raise_for_status()

data_dir: str = os.path.join(PROJECT_DIR, 'dataset')
os.makedirs(data_dir, exist_ok=True)

if not os.listdir(data_dir):
    with zipfile.Zipfile(io.BytesIO(request.content)) as z:
        z.extractall(data_dir)

all_texts: dict = {}

for author in CLASS_LIST:
    all_texts[author] = ''
    for path in (
        glob.glob(f'./dataset/prose/{author}/*.txt') +
        glob.glob(f'./dataset/poems/{author}/*.txt')
    ):
        with open(f'{path}', 'r', errors='ignore') as file:
            text = file.read()
        
        all_texts[author] += '' + text.replace('\n', ' ')

tokenizer = Tokenizer(
    num_words=NUM_WORDS, filters=FILTERS,
    lower=True, split=' ',
    oov_token='неизвестное_слово', char_level=False
)

tokenizer.fit_on_texts(all_texts.values())
items = list(tokenizer.word_index.items())
seq_train = tokenizer.texts_to_sequences(all_texts.values())

sizes = np.array([len(seq) for seq in seq_train])
median = int(np.median(sizes))

class_list_balance = []
seq_train_balance = []

for author, seq in zip(CLASS_LIST, seq_train):
    if len(seq) > median * 0.6:
        class_list_balance.append(author)
        seq_train_balance.append(seq[:median])

sizes_balance = np.array([len(seq) for seq in seq_train_balance])