# Лабораторная работа №3: Сверточные нейронные сети

## Задание

Классификация изображений букв A-J (notMNIST) с помощью CNN.

## Установка

```bash
pip install -r requirements.txt
```

## Запуск

```bash
python cnn_notmnist.py
```

## Задания

1. **CNN с 2 сверточными слоями** - conv-relu-pool → conv-relu-pool → fc-relu → fc
2. **Pooling-only сеть** - демонстрирует роль сверточных слоев
3. **LeNet-5** - классическая архитектура (conv-tanh-pool → conv-tanh-pool → fc-tanh → fc)
