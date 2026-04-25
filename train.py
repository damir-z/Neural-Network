import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import json


# Трансформации для фотографий
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Загружаем датасет из папки dataset/
dataset = datasets.ImageFolder('dataset_new', transform = transform)

#Делим на обучение и тесты - 80% / 20%
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_data, val_data = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size = 32, shuffle = True)
val_loader = DataLoader(val_data, batch_size = 32, shuffle = False)

print(f"Всего фото: {len(dataset)}")
print(f"Обучение: {train_size} фото")
print(f"Проверка: {val_size} фото")
print(f"Животные: {dataset.classes}")


#Загружаем MobileNet_V2
model = models.mobilenet_v2(weights = 'DEFAULT')
for param in model.parameters():
    param.requires_grad = False
    
#Заменяем последний слой под 10 животных
num_animals = len(dataset.classes)
model.classifier[1] = nn.Linear(1280, num_animals)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier[1].parameters(), lr = 0.001)

print(f"\nМодель готова! Классов: {num_animals}")


epochs = 5

print("\nНачинаем обучение...")

for epoch in range(epochs):
    
    #---Обучение------------
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    for images, labels in train_loader:
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_correct += (predicted == labels).sum().item()
        train_total += labels.size(0)
        
        
    #---Проверка-------------
    model.eval()
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)
            
    train_acc = 100 * train_correct / train_total
    val_acc = 100 * val_correct / val_total
    
    print(f"Эпоха {epoch+1}/{epochs} | "
          f"Loss: {train_loss:.2f} | "
          f"Обучение: {train_acc:.1f}% | "
          f"Проверка: {val_acc:.1f}%")
    
    
    
torch.save(model.state_dict(), 'model.pth')
with open('classes.json', 'w') as f:
    json.dump(dataset.classes, f)
    
print("\nМодель сохранена!")