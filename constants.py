import os


PROJECT_DIR: str = os.path.dirname(__file__)

CLASS_LIST = [
    "Dostoevsky", "Tolstoy", "Turgenev", "Chekhov",
    "Lermontov", "Blok", "Pushkin", "Gogol",
    "Gorky", "Herzen", "Bryusov", "Nekrasov"
]

for author in CLASS_LIST:
    print(author)