"""
Фітнес-функція: тренування CNN моделі та оцінка точності
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Приховати TensorFlow warnings

import numpy as np
import tensorflow as tf

# Налаштування для оптимального використання пам'яті (Metal на Mac)
try:
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
except:
    pass

# Оптимізація для Apple Silicon
# XLA compilation вимкнено - конфліктує з Metal на Mac
# tf.config.optimizer.set_jit(True)

from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from typing import Tuple, Optional
import config
from chromosome import Chromosome
from dataset_loader import load_dataset as load_military_vehicles_dataset


def build_model(chromosome: Chromosome, input_shape: tuple) -> keras.Model:
    """
    Будує CNN Keras модель з хромосоми
    """
    model = models.Sequential()
    
    first_layer = True
    
    for i, layer in enumerate(chromosome.layers):
        if layer.layer_type == 'conv2d':
            if first_layer:
                model.add(layers.Conv2D(
                    layer.filters,
                    (layer.kernel_size, layer.kernel_size),
                    activation=layer.activation,
                    padding='same',
                    input_shape=input_shape
                ))
                first_layer = False
            else:
                model.add(layers.Conv2D(
                    layer.filters,
                    (layer.kernel_size, layer.kernel_size),
                    activation=layer.activation,
                    padding='same'
                ))
        
        elif layer.layer_type == 'maxpool':
            model.add(layers.MaxPooling2D(
                pool_size=(layer.pool_size, layer.pool_size)
            ))
        
        elif layer.layer_type == 'flatten':
            model.add(layers.Flatten())
        
        elif layer.layer_type == 'dense':
            model.add(layers.Dense(
                layer.neurons,
                activation=layer.activation
            ))
        
        elif layer.layer_type == 'dropout':
            model.add(layers.Dropout(layer.rate))
        
        elif layer.layer_type == 'batch_norm':
            model.add(layers.BatchNormalization())
    
    return model


def get_optimizer(chromosome: Chromosome):
    """Повертає оптимізатор з хромосоми"""
    lr = chromosome.learning_rate
    
    if chromosome.optimizer == 'adam':
        return optimizers.Adam(learning_rate=lr)
    elif chromosome.optimizer == 'sgd':
        return optimizers.SGD(learning_rate=lr, momentum=0.9)
    elif chromosome.optimizer == 'rmsprop':
        return optimizers.RMSprop(learning_rate=lr)
    else:
        return optimizers.Adam(learning_rate=lr)


def evaluate_fitness(chromosome: Chromosome, 
                     X_train: np.ndarray, 
                     y_train: np.ndarray,
                     X_val: np.ndarray,
                     y_val: np.ndarray,
                     epochs: int,
                     verbose: int = 1,
                     return_model: bool = False) -> Tuple[float, keras.Model]:
    """
    Оцінює фітнес хромосоми через тренування CNN моделі
    Повертає точність на валідаційному наборі та (опціонально) натреновану модель
    
    Args:
        return_model: Якщо True, повертає (fitness, model), інакше тільки fitness
    """
    
    try:
        # Будуємо модель
        input_shape = X_train.shape[1:]  # (64, 64, 3)
        model = build_model(chromosome, input_shape)
        
        # Компілюємо модель
        model.compile(
            optimizer=get_optimizer(chromosome),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # NOTE: WeightsValidationCallback видалено для спрощення системи
        
        # Тренуємо модель
        history = model.fit(
            X_train, y_train,
            batch_size=chromosome.batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            verbose=1,  # Завжди показуємо прогрес по епохах
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_accuracy',  # Моніторимо accuracy
                    patience=3,  # 3 епохи без покращення → зупинка
                    mode='max',  # Максимізуємо accuracy
                    restore_best_weights=True,
                    min_delta=0.001  # Мінімальне покращення 0.1%
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=3,
                    min_lr=0.00001,
                    verbose=0
                )
            ]
        )
        
        # NOTE: Перевірка weights_validator видалена
        
        # Беремо НАЙКРАЩУ val_accuracy з усіх епох (не фінальну!)
        best_val_accuracy = max(history.history['val_accuracy'])
        best_epoch = history.history['val_accuracy'].index(best_val_accuracy) + 1
        total_epochs = len(history.history['val_accuracy'])
        
        # Інформативне логування - показуємо на якій епосі була найкраща accuracy
        if best_epoch < total_epochs:
            # Найкраща не в кінці - є overfitting
            final_acc = history.history['val_accuracy'][-1]
            print(f"   📊 Best: epoch {best_epoch}/{total_epochs} ({best_val_accuracy:.4f}), final: {final_acc:.4f} ⚠️")
        else:
            # Найкраща в кінці - модель ще вчиться
            print(f"   📊 Best: epoch {best_epoch}/{total_epochs} ({best_val_accuracy:.4f}) ✓")
        
        val_accuracy = best_val_accuracy
        
        # Повертаємо результат
        if return_model:
            return val_accuracy, model
        else:
            # Очищуємо пам'ять якщо модель не потрібна
            del model
            tf.keras.backend.clear_session()
            return val_accuracy
    
    except Exception as e:
        print(f"Помилка при тренуванні моделі: {e}")
        # Повертаємо низький фітнес у випадку помилки
        if return_model:
            return 0.0, None
        else:
            return 0.0


def load_dataset(subset_size: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Завантажує Military Vehicles датасет
    
    Args:
        subset_size: Розмір вибірки (для fast mode)
    """
    return load_military_vehicles_dataset(subset_size=subset_size)


def get_dataset_info() -> Tuple[tuple, int]:
    """Повертає input_shape та output_dim для Military Vehicles"""
    input_shape = (64, 64, 3)  # Military Vehicles: 64x64 RGB
    output_dim = 6  # 6 класів
    return input_shape, output_dim
