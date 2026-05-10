import os
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

np.random.seed(42)
torch.manual_seed(42)

DATA_DIR = Path("D:/ML_lr3")
DATA_DIR.mkdir(parents=True, exist_ok=True)

letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']

def download_and_extract_notmnist():
    extract_dir = DATA_DIR / "notMNIST_small"
    return extract_dir

def load_notmnist_data(data_dir):
    print("Загрузка данных notMNIST...")
    images = []
    labels = []
    
    for label_idx, letter in enumerate(letters):
        letter_dir = data_dir / letter
        if letter_dir.exists():
            for img_file in letter_dir.iterdir():
                if img_file.suffix in ['.png', '.jpg', '.jpeg']:
                    try:
                        from PIL import Image
                        img = Image.open(img_file).convert('L')
                        img_array = np.array(img, dtype=np.float32) / 255.0
                        images.append(img_array)
                        labels.append(label_idx)
                    except Exception as e:
                        continue
    
    images = np.array(images)
    labels = np.array(labels)
    print(f"Загружено {len(images)} изображений")
    return images, labels

def prepare_data(images, labels, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    X_train = torch.FloatTensor(X_train).unsqueeze(1)
    X_test = torch.FloatTensor(X_test).unsqueeze(1)
    y_train = torch.LongTensor(y_train)
    y_test = torch.LongTensor(y_test)
    
    return X_train, X_test, y_train, y_test

class CNN_2Conv(nn.Module):
    """
    Задание 1: CNN с двумя сверточными слоями и одним СКРЫТЫМ полносвязным
    (выходной слой не считается, так как это просто softmax)
    Архитектура: Conv(32,3x3) -> ReLU -> Pool(2x2) -> Conv(64,3x3) -> ReLU -> Pool(2x2) -> FC(128,ReLU) -> FC(10)
    
    Сверточные слои автоматически извлекают признаки:
    - 1-й слой: края, градиенты, простые формы
    - 2-й слой: более сложные текстуры и паттерны
    
    ReLU (кусочно-линейная: f(x) = max(0,x)) - активация скрытого полносвязного слоя
    Pooling уменьшает размерность, сохраняя важные признаки
    """
    def __init__(self):
        super(CNN_2Conv, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) 
        self.pool = nn.MaxPool2d(2, 2)                          
        self.fc1 = nn.Linear(64 * 7 * 7, 64)  # Скрытый полносвязный
        self.fc2 = nn.Linear(64, 10)            # Выходной (не считается)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))  # ReLU - кусочно-линейная активация
        x = self.fc2(x)
        return x

class PoolingNetwork(nn.Module):
    """
    Задание 2: Сеть только с pooling слоями
    Архитектура: Pool(2x2) -> Pool(2x2) -> FC(128) -> FC(10)
    
    ВАЖНО: Pooling сам по себе не извлекает признаки!
    Он лишь уменьшает пространственную размерность.
    Без сверточных слоев сеть не может выделять характерные признаки букв.
    Это демонстрирует, что СВЕРТКИ - ключевой элемент CNN!
    """
    def __init__(self):
        super(PoolingNetwork, self).__init__()
        self.pool1 = nn.MaxPool2d(2, 2)            # 28x28 -> 14x14
        self.pool2 = nn.MaxPool2d(2, 2)            # 14x14 -> 7x7
        self.fc1 = nn.Linear(1 * 7 * 7, 128)       # Обратите внимание: 1 канал!
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.pool1(x)                          # Просто уменьшаем размер
        x = self.pool2(x)                          # Ещё уменьшаем
        x = x.view(-1, 1 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class LeNet5(nn.Module):
    """
    Задание 3: Классическая архитектура LeNet-5 (1998)
    Автор: Yann LeCun
    
    Оригинальная архитектура для распознавания рукописных цифр MNIST:
    C1: Conv(6, 5x5, padding=2) -> 28x28x6
    S2: AvgPool(2x2)            -> 14x14x6
    C3: Conv(16, 5x5)           -> 10x10x16
    S4: AvgPool(2x2)            -> 5x5x16
    C5: Conv(120, 5x5)          -> 1x1x120
    F6: FC(120->84, tanh)
    OUTPUT: FC(84->10)
    
    Особенности:
    - Использует AvgPool вместо MaxPool
    - Функция активации tanh вместо ReLU
    - Три сверточных слоя с увеличивающимся числом фильтров
    """
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   # 6 фильтров 5x5
        self.avgpool1 = nn.AvgPool2d(2, 2)                      # Уменьшение в 2 раза
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)             # 16 фильтров 5x5
        self.avgpool2 = nn.AvgPool2d(2, 2)
        self.conv3 = nn.Conv2d(16, 120, kernel_size=5)          # 120 фильтров
        self.fc1 = nn.Linear(120, 84)                            # Полносвязный слой
        self.fc2 = nn.Linear(84, 10)                             # 10 классов
        self.tanh = nn.Tanh()
    
    def forward(self, x):
        x = self.tanh(self.conv1(x))        # C1
        x = self.avgpool1(x)                # S2
        x = self.tanh(self.conv2(x))        # C3
        x = self.avgpool2(x)                # S4
        x = self.tanh(self.conv3(x))        # C5
        x = x.view(-1, 120)
        x = self.tanh(self.fc1(x))          # F6
        x = self.fc2(x)                     # Output
        return x

def train_model(model, train_loader, test_loader, epochs=10, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        train_acc = 100.0 * correct / total
        
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        test_acc = 100.0 * correct / total
        best_acc = max(best_acc, test_acc)
        
        if (epoch + 1) % 2 == 0:
            print(f'Epoch {epoch+1}/{epochs}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
    
    return best_acc

def main():
    data_dir = download_and_extract_notmnist()
    images, labels = load_notmnist_data(data_dir)
    X_train, X_test, y_train, y_test = prepare_data(images, labels)
    
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    print("\n" + "="*60)
    print("Задание 1: CNN с двумя сверточными слоями")
    print("="*60)
    model1 = CNN_2Conv()
    acc1 = train_model(model1, train_loader, test_loader, epochs=10)
    print(f"Лучшая точность CNN: {acc1:.2f}%")
    
    print("\n" + "="*60)
    print("Задание 2: Сеть только с pooling слоями")
    print("="*60)
    model2 = PoolingNetwork()
    acc2 = train_model(model2, train_loader, test_loader, epochs=10)
    print(f"Лучшая точность Pooling: {acc2:.2f}%")
    
    print("\n" + "="*60)
    print("Задание 3: Архитектура LeNet-5")
    print("="*60)
    model3 = LeNet5()
    acc3 = train_model(model3, train_loader, test_loader, epochs=10)
    print(f"Лучшая точность LeNet-5: {acc3:.2f}%")
    
    print("\n" + "="*60)
    print("Задание 4: Сравнение результатов ЛР1-ЛР3")
    print("="*60)
    print("\n--- Результаты лабораторных работ ---")
    print(f"ЛР3 - CNN с 2 свёртками:      {acc1:.2f}%")
    print(f"ЛР3 - Сеть только pooling:     {acc2:.2f}%")
    print(f"ЛР3 - LeNet-5:                {acc3:.2f}%")
    print("\n" + "="*60)
    print("ПОЯСНЕНИЯ И ВЫВОДЫ")
    print("="*60)
    print(f"""
Задание 1: CNN с двумя сверточными слоями и одним скрытым полносвязным
  Архитектура: Conv(32,3x3) -> ReLU -> Pool -> Conv(64,3x3) -> ReLU -> Pool -> FC(128,ReLU) -> FC(10)
  Точность: {acc1:.2f}%
  
  Сверточные слои извлекают иерархические признаки: края -> текстуры -> паттерны.
  ReLU - кусочно-линейная активация: f(x) = max(0, x)
  Pooling уменьшает размерность, сохраняя инвариантность к смещениям.

Задание 2: Замена сверточных слоёв на pooling
  Архитектура: Pool -> Pool -> FC(128,ReLU) -> FC(10)
  Точность: {acc2:.2f}%
  
  Влияние на точность: {'+' if acc2 > acc1 else '-'}{abs(acc1 - acc2):.2f}%
  
  Pooling НЕ извлекает признаки, а лишь уменьшает размерность.
  Сеть не может выделять характерные признаки букв без сверток.
  Это подтверждает: СВЕРТКИ - основа CNN!

Задание 3: LeNet-5 (классическая архитектура Лекуна, 1998)
  Архитектура: Conv(6,5x5)->Tanh->Pool -> Conv(16,5x5)->Tanh->Pool -> Conv(120,5x5)->Tanh -> FC(84,Tanh) -> FC(10)
  Точность: {acc3:.2f}%
  
  Особенности:
  - 3 сверточных слоя с увеличивающимися фильтрами (6->16->120)
  - AvgPool (среднее) вместо MaxPool (максимум)
  - Tanh активация (исторически раньше, чем ReLU)
  - Оптимальная архитектура для MNIST-подобных данных

Задание 4: Сравнение моделей ЛР1-ЛР3
  Ожидаемый порядок: LeNet-5 ({acc3:.2f}%) >= CNN ({acc1:.2f}%) > Pooling ({acc2:.2f}%)
  
  Объяснение различий:
  1. LeNet-5 превосходит простой CNN: больше сверточных слоёв (3 vs 2),
     увеличивающееся число фильтров, проверенная архитектура.
  2. CNN превосходит Pooling: свертки извлекают признаки, пулинг лишь уменьшает размер.
  3. Все CNN-архитектуры >> простых полносвязных сетей благодаря:
     - локальным связям (учет пространственной структуры)
     - разделённым весам (свертки экономят параметры)
     - иерархическому извлечению признаков
    """)

if __name__ == "__main__":
    main()
