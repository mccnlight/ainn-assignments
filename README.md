# Метеорологический Мониторинг и Анализ Временных Рядов 🌦️

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-API-red.svg)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Данный репозиторий содержит материалы комплексного исследовательского проекта по анализу, прогнозированию и выявлению аномалий в метеорологических временных рядах на основе набора данных **Jena Weather 2025**. 

Проект выполнен в рамках курса «Искусственный интеллект и нейронные сети» (Astana IT University).

---

## 📌 Описание проекта

Цель проекта — разработка робастной интеллектуальной системы мониторинга погодных условий. В ходе работы был реализован полный пайплайн машинного обучения: от инженерии признаков до построения ансамбля глубоких нейронных сетей различного назначения. 

**Проект разбит на 6 ключевых этапов:**

1.  **EDA и Feature Engineering:** Очистка данных, создание временных лагов и скользящих окон.
2.  **Базовая регрессия (MLP vs DNN):** Сравнение полносвязных архитектур разной глубины для предсказания температуры.
3.  **Рекуррентные сети (LSTM):** Прогнозирование временных рядов с учетом долгосрочной памяти (оптимальное окно — 24 шага).
4.  **Классификация (1D CNN):** Бинаризация целевой переменной и классификация температурных режимов с помощью одномерных сверток.
5.  **Шумоподавление (Autoencoders):** Использование 1D ConvAutoencoder для очистки данных от искусственного гауссова шума.
6.  **Поиск аномалий (Siamese Networks):** Метрическое обучение с использованием Contrastive Loss для выявления аномальных погодных паттернов.

---

## 📂 Структура репозитория

```text
.
├── data/                  # Директория для данных
│   └── processed_weather_data.csv # Обработанные данные с новыми признаками
├── models/                # Сохраненные веса обученных моделей
│   ├── mlp_best.h5        # Модель MLP (Регрессия)
│   ├── lstm_best.h5       # Модель LSTM (Прогнозирование)
│   ├── cnn_classifier.h5  # 1D CNN Классификатор
│   ├── autoencoder.h5     # ConvAutoencoder (Denoising)
│   └── siamese_anomaly.h5 # Сиамская сеть (Anomaly Detection)
├── notebooks/             # Исполняемые Jupyter Notebooks
│   ├── Assignment_1.ipynb # EDA & Feature Engineering
│   ├── Assignment_2.ipynb # MLP & DNN Regression
│   ├── Assignment_3.ipynb # Time-series Forecasting (LSTM)
│   ├── Assignment_4.ipynb # 1D CNN Classification
│   ├── Assignment_5.ipynb # Denoising Autoencoder
│   └── Assignment_6.ipynb # Siamese Anomaly Detection
├── reports/               # Итоговые отчеты по каждому этапу
│   ├── AINN Assignment 1 Nurpeissov Alisher.pdf
│   ├── ...
│   └── AINN Assignment 6 Nurpeissov Alisher.pdf
├── requirements.txt       # Зависимости проекта
└── README.md              # Описание проекта
```

---

## 🚀 Установка и запуск

1.  **Склонируйте репозиторий:**
    ```bash
    git clone https://github.com/mccnlight/ainn-assignments.git
    cd ainn-assignments
    ```

2.  **Настройте виртуальное окружение:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Для Linux/Mac
    # или
    venv\Scripts\activate     # Для Windows
    ```

3.  **Установите зависимости:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Запустите Jupyter Notebook:**
    ```bash
    jupyter notebook
    ```

---

## 📊 Основные результаты

*   **LSTM:** Достигнута высокая точность прогнозирования (MAE: 0.19°C) при использовании окна в 24 шага.
*   **1D CNN:** Точность бинарной классификации состояний атмосферы превысила **96%**.
*   **Siamese Network:** Система поиска аномалий продемонстрировала высокую способность к обобщению (F1-score: ~0.95) при выделении нетипичных температурных скачков.

---

## 🛠️ Стек технологий

*   **Язык:** Python 3.8+
*   **DL Фреймворки:** TensorFlow 2.x, Keras
*   **Анализ данных:** Pandas, NumPy, Scikit-Learn
*   **Визуализация:** Matplotlib, Seaborn

---

## 👤 Автор

*   **Нурпеисов Алишер** — Студент группы AAI-2503M, Astana IT University.