"""
Хромосома для генетичного алгоритму NAS
Кодує структуру мережі + параметри тренування
"""

import random
import copy
from typing import List, Dict, Any
import config


class Layer:
    """Представлення одного шару мережі"""
    
    def __init__(self, layer_type: str, neurons: int = None, 
                 activation: str = None, rate: float = None,
                 filters: int = None, kernel_size: int = None,
                 pool_size: int = None):
        self.layer_type = layer_type
        # Dense параметри
        self.neurons = neurons
        self.activation = activation
        # Dropout параметри
        self.rate = rate
        # Conv2D параметри
        self.filters = filters
        self.kernel_size = kernel_size
        # MaxPool параметри
        self.pool_size = pool_size
    
    def to_dict(self) -> Dict:
        return {
            'type': self.layer_type,
            'neurons': self.neurons,
            'activation': self.activation,
            'rate': self.rate,
            'filters': self.filters,
            'kernel_size': self.kernel_size,
            'pool_size': self.pool_size
        }
    
    def __repr__(self):
        if self.layer_type == 'conv2d':
            return f"Conv2D({self.filters}, {self.kernel_size}x{self.kernel_size}, {self.activation})"
        elif self.layer_type == 'maxpool':
            return f"MaxPool({self.pool_size}x{self.pool_size})"
        elif self.layer_type == 'dense':
            return f"Dense({self.neurons}, {self.activation})"
        elif self.layer_type == 'dropout':
            return f"Dropout({self.rate:.2f})"
        elif self.layer_type == 'batch_norm':
            return "BatchNorm()"
        elif self.layer_type == 'flatten':
            return "Flatten()"
        return self.layer_type


class Chromosome:
    """Хромосома: структура мережі + гіперпараметри"""
    
    def __init__(self):
        # Структурна частина
        self.layers: List[Layer] = []
        
        # Параметрична частина
        self.learning_rate: float = 0.001
        self.batch_size: int = 32
        self.optimizer: str = 'adam'
        
        # Фітнес
        self.fitness: float = 0.0
        self.trained: bool = False
    
    def validate_architecture(self) -> bool:
        """
        Перевірити чи архітектура валідна для Keras
        
        Правила:
        1. BatchNorm тільки після Conv2D або Dense
        2. Після Flatten тільки Dense/Dropout
        3. Не більше 2 однакових utility-шарів підряд (BatchNorm, MaxPool)
        4. Не більше 3 MaxPool для 32x32 зображень
        """
        if not self.layers:
            return False
        
        has_flatten = False
        consecutive_same = 0
        prev_type = None
        maxpool_count = 0
        
        for i, layer in enumerate(self.layers):
            layer_type = layer.layer_type
            
            # Правило 1: BatchNorm тільки після Conv2D або Dense (НЕ після MaxPool, Flatten, Dropout)
            if layer_type == 'batch_norm':
                if i == 0:  # BatchNorm не може бути першим
                    print(f"❌ Валідація: BatchNorm не може бути першим шаром")
                    return False
                prev_layer = self.layers[i-1]
                if prev_layer.layer_type not in ['conv2d', 'dense']:
                    print(f"❌ Валідація: BatchNorm після {prev_layer.layer_type} (має бути після conv2d/dense)")
                    return False
            
            # Правило 2: Після Flatten тільки Dense/Dropout (БЕЗ BatchNorm!)
            if has_flatten:
                if layer_type in ['conv2d', 'maxpool', 'batch_norm']:
                    print(f"❌ Валідація: {layer_type} після Flatten (заборонено)")
                    return False
            
            if layer_type == 'flatten':
                has_flatten = True
            
            # Правило 3: Не більше 2 однакових utility-шарів підряд
            if layer_type in ['batch_norm', 'maxpool', 'dropout']:
                if layer_type == prev_type:
                    consecutive_same += 1
                    if consecutive_same >= 2:  # 3 підряд = заборонено
                        return False
                else:
                    consecutive_same = 0
            else:
                consecutive_same = 0
            
            # Правило 4: Лічильник MaxPool
            if layer_type == 'maxpool':
                maxpool_count += 1
                if maxpool_count > 3:  # Максимум 3 MaxPool для 32x32
                    return False
            
            prev_type = layer_type
        
        return True
    
    @staticmethod
    def random(input_shape: tuple, output_dim: int) -> 'Chromosome':
        """Створює випадкову CNN хромосому"""
        chromo = Chromosome()
        
        # Генеруємо випадкову CNN структуру
        num_layers = random.randint(config.MIN_LAYERS, config.MAX_LAYERS)
        
        has_flatten = False
        has_conv = False
        
        for i in range(num_layers):
            # ПЕРШИЙ ШАР ЗАВЖДИ Conv2D!
            if i == 0:
                layer_type = 'conv2d'
            # Спочатку conv шари, потім dense
            elif not has_flatten:
                # Не дозволяємо MaxPool/Dropout якщо ще немає Conv2D
                if not has_conv:
                    layer_type = random.choice(['conv2d', 'batch_norm', 'flatten'])
                else:
                    layer_type = random.choice(['conv2d', 'maxpool', 'batch_norm', 'flatten'])
            else:
                # Після flatten тільки dense/dropout (НЕ batch_norm!)
                layer_type = random.choice(['dense', 'dropout'])
            
            if layer_type == 'conv2d':
                filters = random.choice([32, 64, 128])  # Збільшено мінімум до 32
                kernel_size = random.choice(config.KERNEL_SIZES)
                activation = random.choice(config.ACTIVATION_FUNCTIONS)
                # Додаємо Conv2D
                chromo.layers.append(Layer('conv2d', filters=filters, 
                                          kernel_size=kernel_size, 
                                          activation=activation))
                # ЗАВЖДИ додаємо BatchNorm після Conv2D (як в робочому проекті)
                chromo.layers.append(Layer('batch_norm'))
                has_conv = True
            
            elif layer_type == 'maxpool':
                pool_size = random.choice(config.POOL_SIZES)
                chromo.layers.append(Layer('maxpool', pool_size=pool_size))
            
            elif layer_type == 'flatten':
                chromo.layers.append(Layer('flatten'))
                has_flatten = True
            
            elif layer_type == 'dense':
                neurons = random.choice([32, 64, 128, 256])  # Обмежено до 256
                activation = random.choice(config.ACTIVATION_FUNCTIONS)
                chromo.layers.append(Layer('dense', neurons=neurons, activation=activation))
                # Додаємо Dropout після Dense для боротьби з overfitting
                dropout_rate = random.uniform(*config.DROPOUT_RATE_RANGE)
                chromo.layers.append(Layer('dropout', rate=dropout_rate))
            
            elif layer_type == 'dropout':
                rate = random.uniform(*config.DROPOUT_RATE_RANGE)
                chromo.layers.append(Layer('dropout', rate=rate))
            
            elif layer_type == 'batch_norm':
                chromo.layers.append(Layer('batch_norm'))
        
        # Переконуємось що є flatten перед dense шарами
        if not has_flatten:
            chromo.layers.append(Layer('flatten'))
        
        # Додаємо вихідний шар
        chromo.layers.append(Layer('dense', neurons=output_dim, activation='softmax'))
        
        # Генеруємо гіперпараметри
        chromo.learning_rate = random.uniform(*config.LEARNING_RATE_RANGE)
        chromo.batch_size = random.choice([16, 32])  # Обмежено для 128x128 зображень
        chromo.optimizer = random.choice(config.OPTIMIZERS)
        
        # Перевіряємо валідність архітектури
        if not chromo.validate_architecture():
            # Якщо невалідна - генеруємо нову (рекурсивно, макс 100 спроб)
            return Chromosome.random(input_shape, output_dim)
        
        return chromo
    
    def to_dict(self) -> Dict[str, Any]:
        """Конвертує хромосому в словник"""
        return {
            'layers': [layer.to_dict() for layer in self.layers],
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'optimizer': self.optimizer,
            'fitness': self.fitness
        }
    
    def copy(self) -> 'Chromosome':
        """Створює глибоку копію хромосоми"""
        return copy.deepcopy(self)
    
    def validate_and_fix(self) -> None:
        """Валідує і виправляє архітектуру CNN"""
        if len(self.layers) < 2:
            return
        
        # Видаляємо вихідний шар
        output_layer = self.layers[-1]
        layers = self.layers[:-1]
        
        # Знаходимо позицію flatten
        flatten_idx = None
        for i, layer in enumerate(layers):
            if layer.layer_type == 'flatten':
                flatten_idx = i
                break
        
        fixed_layers = []
        
        if flatten_idx is not None:
            # Є flatten - валідуємо дві частини
            # До flatten - тільки CNN шари
            for i, layer in enumerate(layers[:flatten_idx + 1]):
                if layer.layer_type in ['conv2d', 'maxpool', 'dropout', 'batch_norm', 'flatten']:
                    # Перевіряємо BatchNorm - він може бути тільки після Conv2D
                    if layer.layer_type == 'batch_norm':
                        if i > 0 and fixed_layers and fixed_layers[-1].layer_type == 'conv2d':
                            fixed_layers.append(layer)
                        # Інакше пропускаємо цей BatchNorm
                    else:
                        fixed_layers.append(layer)
            
            # Після flatten - тільки Dense/Dropout (НЕ batch_norm!)
            for layer in layers[flatten_idx + 1:]:
                if layer.layer_type in ['dense', 'dropout']:
                    fixed_layers.append(layer)
        else:
            # Немає flatten - додаємо його
            # Спочатку CNN шари
            for i, layer in enumerate(layers):
                if layer.layer_type in ['conv2d', 'maxpool', 'dropout', 'batch_norm']:
                    # Перевіряємо BatchNorm - він може бути тільки після Conv2D
                    if layer.layer_type == 'batch_norm':
                        if fixed_layers and fixed_layers[-1].layer_type == 'conv2d':
                            fixed_layers.append(layer)
                        # Інакше пропускаємо цей BatchNorm
                    else:
                        fixed_layers.append(layer)
            
            # Додаємо flatten
            fixed_layers.append(Layer('flatten'))
            
            # Потім Dense/Dropout (НЕ batch_norm!)
            for layer in layers:
                if layer.layer_type in ['dense', 'dropout']:
                    fixed_layers.append(layer)
        
        # Переконуємось що є хоч один Conv2D
        has_conv = any(l.layer_type == 'conv2d' for l in fixed_layers)
        if not has_conv:
            # Додаємо базовий Conv2D на початок
            fixed_layers.insert(0, Layer('conv2d', filters=32, kernel_size=3, activation='relu'))
        
        # Повертаємо вихідний шар
        fixed_layers.append(output_layer)
        self.layers = fixed_layers
    
    def __repr__(self):
        layers_str = ' -> '.join([str(layer) for layer in self.layers])
        return f"Chromosome(fitness={self.fitness:.4f}, lr={self.learning_rate:.4f}, " \
               f"opt={self.optimizer}, layers=[{layers_str}])"
