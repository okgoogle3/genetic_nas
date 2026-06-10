"""
Конфігурація генетичного алгоритму для NAS
"""

# Параметри популяції (оптимізовано для швидкості)
POPULATION_SIZE_FAST = 4  # 4 моделі для швидкості
NUM_GENERATIONS_FAST = 3  # 3 покоління для швидких тестів

POPULATION_SIZE_FULL = 8  # Збільшено з 5 до 8
NUM_GENERATIONS_FULL = 15  # Збільшено з 10 до 15

# За замовчуванням (будуть перевизначені в main.py)
POPULATION_SIZE = POPULATION_SIZE_FAST
NUM_GENERATIONS = NUM_GENERATIONS_FAST

# Параметри генетичних операторів
CROSSOVER_RATE = 0.7  # Зменшено для більшої різноманітності
MUTATION_RATE = 0.4   # Збільшено з 0.2 до 0.4 для більших змін
TOURNAMENT_SIZE = 2   # Зменшено з 3 до 2 (менший тиск селекції)

# Параметри тренування (оптимізовано для швидкості)
TRAINING_EPOCHS_FULL = 50  # Зменшено з 100 до 50 для швидкості
TRAINING_EPOCHS_FAST = 5   # 5 епох для кращої оцінки
BATCH_SIZE = 128  # Збільшено з 64 до 128 для стабільності
VALIDATION_SPLIT = 0.2

# Розмір вибірки для режимів
DATASET_SUBSET_FAST = 10000  # 10k зображень для fast mode (замість 50k)
DATASET_SUBSET_FULL = None   # Весь датасет для full mode

# Обмеження на структуру мережі (оптимізовано для GPU L4 + 128x128 зображень)
MIN_LAYERS = 3
MAX_LAYERS = 5  # Зменшено з 6 до 5 для економії GPU пам'яті
MIN_NEURONS = 64  # Збільшено з 32 до 64
MAX_NEURONS = 256  # Збільшено з 128 до 256

# Параметри CNN (оптимізовано для GPU пам'яті та 64x64 зображень)
MIN_FILTERS = 16  # Зменшено для економії пам'яті
MAX_FILTERS = 64  # Зменшено з 96 до 64 для економії GPU пам'яті
KERNEL_SIZES = [3]  # Тільки 3x3 - найстабільніше
POOL_SIZES = [2]  # Тільки 2x2

# Можливі типи шарів
LAYER_TYPES = ['conv2d', 'maxpool', 'dense', 'dropout', 'batch_norm', 'flatten']
ACTIVATION_FUNCTIONS = ['relu', 'elu']  # Прибрав selu - менш стабільний
OPTIMIZERS = ['adam', 'sgd', 'rmsprop']  # Генетичний алгоритм вибирає найкращий

# Діапазони гіперпараметрів
LEARNING_RATE_RANGE = (0.0001, 0.001)  # Зменшено ще більше для стабільності
DROPOUT_RATE_RANGE = (0.2, 0.5)  # Збільшено для боротьби з overfitting

# Параметри датасету (оптимізовано для швидкості та GPU пам'яті)
DATASET_PATH = 'data'
IMAGE_SIZE = 64  # Зменшено з 128 до 64 для економії GPU пам'яті (4x швидше!)
NUM_CLASSES = 6  # Military Vehicles: 6 класів

# Режими роботи
MODE_FULL = 'full'
MODE_FAST = 'fast'
