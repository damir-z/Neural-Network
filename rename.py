import os
import shutil

# Словарь перевода
translate = {
    'cane': 'dog',
    'cavallo': 'horse',
    'elefante': 'elephant',
    'farfalla': 'butterfly',
    'gallina': 'chicken',
    'gatto': 'cat',
    'mucca': 'cow',
    'pecora': 'sheep',
    'ragno': 'spider',
    'scoiattolo': 'squirrel'
}

src = './data/raw-img'
dst = './dataset_new'

os.makedirs(dst, exist_ok=True)

for italian, english in translate.items():
    old_path = os.path.join(src, italian)
    new_path = os.path.join(dst, english)
    shutil.copytree(old_path, new_path)
    count = len(os.listdir(new_path))
    print(f"{italian} → {english}: {count} фото")

print("\nГотово! Датасет в папке dataset_new/")