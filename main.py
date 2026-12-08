
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Загрузка встроенного набора данных
digits = load_digits()

# Разделение на тренировочный и тестовый наборы
X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.2, random_state=42)

# Нормализация данных от 0 до 1
X_train_scaled = X_train / 16.0
X_test_scaled = X_test / 16.0

# Создание модели многослойного персептрона
mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)

# Обучение модели
mlp.fit(X_train_scaled, y_train)

# Предсказание классов на тестовых данных
y_pred = mlp.predict(X_test_scaled)

# Оценка точности классификации
accuracy = accuracy_score(y_test, y_pred)
print(f'Точность классификации: {accuracy:.2f}')

# Матрица путаницы для визуализации ошибок
confusion = confusion_matrix(y_test, y_pred)
print("Матрица путаницы:")
print(confusion)

# Сохранение модели для повторного использования
joblib.dump(mlp, 'model.mlp')

# Эксперимент 1: Проверка первой цифры
first_digit_img = digits.images[0]
first_digit_data = first_digit_img.ravel() / 16.0

# Предсказание класса для первой цифры
predicted_first_digit = mlp.predict([first_digit_data])[0]
print(f"Предсказанный класс первой цифры: {predicted_first_digit}")

# Эксперимент 2: Проверка ошибки распознавания
error_index = np.argmax(confusion, axis=None)  # Индекс наибольшего значения в матрице путаницы
row, col = np.unravel_index(error_index, confusion.shape)  # Преобразование индекса в пару индексов
print(f"Ошибка распознавания: истинный класс {row}, предсказанный класс {col}")

# Эксперимент 3: Анализ случайной цифры
random_digit_idx = np.random.randint(len(digits.images))
random_digit_img = digits.images[random_digit_idx]
random_digit_data = random_digit_img.ravel() / 16.0

# Предсказание класса для случайно выбранной цифры
predicted_random_digit = mlp.predict([random_digit_data])[0]
print(f"Предсказанный класс случайной цифры: {predicted_random_digit}")

# Сохранение результатов экспериментов в README.md
with open('README.md', 'w') as f:
    f.write("# Результаты лабораторной работы\n")
    f.write(f"Точность классификации: {accuracy:.2f}\n")
    f.write("\n## Эксперимент 1\n")
    f.write(f"Первая цифра: {predicted_first_digit}\n")
    f.write("\n## Эксперимент 2\n")
    f.write(f"Ошибка распознавания: истинный класс {row}, предсказанный класс {col}\n")
    f.write("\n## Эксперимент 3\n")
    f.write(f"Случайная цифра: {predicted_random_digit}\n")
