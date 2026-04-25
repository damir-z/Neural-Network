import torch 
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json


#Загружаем классы
with open('classes.json', 'r') as f:
    classes = json.load(f)
    
#Транформаций для фотографий(такие же как в train.py)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.225, 0.224, 0.225])
])

#Загружаем модель
model = models.mobilenet_v2(weights = None)
model.classifier[1] = nn.Linear(1280, len(classes))
model.load_state_dict(torch.load('model.pth', map_location='cpu'))
model.eval()

print("Модель загружена!")
print(f"Умеет распознавать: {classes}")


def predict(image_path):
    #Загружаем фото
    image = Image.open(image_path).convert('RGB')
    
    #Применяем трансформацию
    tensor = transform(image).unsqueeze(0)
    
    # Предсказание
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim = 1)[0]
        
    #Результат
    confidence, predicted = torch.max(probabilities, 0)
    animal = classes[predicted.item()]
    percent = confidence.item() * 100
    
    print(f"Животное: {animal.upper()}")
    print(f"Уверенность: {percent:.1f}%")
    print("\nВсе варианты:")
    for i, cls in enumerate(classes):
        bar = '█' * int(probabilities[i].item() * 30)
        print(f"{cls:<12} {probabilities[i].item()*100:5.1f}% {bar}")
    
    return animal, percent
        
        
while True:
    path = input("\nВведи путь к фото (или 'q' для выхода): ")
    if path == 'q':
        break
    try:
        predict(path)
    except Exception as e:
        print(f"Error {e}")

    a