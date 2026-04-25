import kaggle
import zipfile
import os

print("Скачиваем датасет...")
kaggle.api.authenticate()
kaggle.api.dataset_download_files(
    'alessiocorrado99/animals10',
    path = './data',
    unzip = True
)

print("Готово! Файлы в папке data/")
print("Содержимое:", os.listdir('./data'))