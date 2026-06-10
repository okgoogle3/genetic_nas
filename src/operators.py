"""
Генетичні оператори: селекція, кросовер, мутація
"""

import random
import copy
from typing import List, Tuple
import config
from chromosome import Chromosome, Layer


def tournament_selection(population: List[Chromosome], 
                        tournament_size: int = config.TOURNAMENT_SIZE) -> Chromosome:
    """Турнірна селекція"""
    tournament = random.sample(population, tournament_size)
    winner = max(tournament, key=lambda x: x.fitness)
    return winner.copy()


def roulette_wheel_selection(population: List[Chromosome]) -> Chromosome:
    """Рулеточна селекція"""
    total_fitness = sum(ind.fitness for ind in population)
    
    if total_fitness == 0:
        return random.choice(population).copy()
    
    pick = random.uniform(0, total_fitness)
    current = 0
    
    for individual in population:
        current += individual.fitness
        if current > pick:
            return individual.copy()
    
    return population[-1].copy()


def crossover(parent1: Chromosome, parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
    """
    Кросовер двох батьків
    - Структура: одноточковий кросовер для шарів
    - Параметри: усереднення або випадковий вибір
    """
    child1 = Chromosome()
    child2 = Chromosome()
    
    # Кросовер структури (шарів)
    if len(parent1.layers) > 1 and len(parent2.layers) > 1:
        # Виключаємо останній шар (вихідний)
        p1_layers = parent1.layers[:-1]
        p2_layers = parent2.layers[:-1]
        
        # Одноточковий кросовер
        if len(p1_layers) > 0 and len(p2_layers) > 0:
            point1 = random.randint(0, len(p1_layers))
            point2 = random.randint(0, len(p2_layers))
            
            child1.layers = copy.deepcopy(p1_layers[:point1] + p2_layers[point2:])
            child2.layers = copy.deepcopy(p2_layers[:point2] + p1_layers[point1:])
        else:
            child1.layers = copy.deepcopy(p1_layers)
            child2.layers = copy.deepcopy(p2_layers)
    else:
        child1.layers = copy.deepcopy(parent1.layers[:-1])
        child2.layers = copy.deepcopy(parent2.layers[:-1])
    
    # Додаємо вихідний шар назад
    child1.layers.append(copy.deepcopy(parent1.layers[-1]))
    child2.layers.append(copy.deepcopy(parent2.layers[-1]))
    
    # Кросовер параметрів (усереднення)
    child1.learning_rate = (parent1.learning_rate + parent2.learning_rate) / 2
    child2.learning_rate = (parent1.learning_rate + parent2.learning_rate) / 2
    
    child1.batch_size = random.choice([parent1.batch_size, parent2.batch_size])
    child2.batch_size = random.choice([parent1.batch_size, parent2.batch_size])
    
    child1.optimizer = random.choice([parent1.optimizer, parent2.optimizer])
    child2.optimizer = random.choice([parent1.optimizer, parent2.optimizer])
    
    # Валідуємо і виправляємо архітектуру після кросоверу
    child1.validate_and_fix()
    child2.validate_and_fix()
    
    return child1, child2


def mutate_structure(chromosome: Chromosome) -> None:
    """Мутація структури CNN мережі"""
    mutation_type = random.choice(['add', 'remove', 'modify'])
    
    # Виключаємо вихідний шар з мутацій
    layers_without_output = chromosome.layers[:-1]
    output_layer = chromosome.layers[-1]
    
    if mutation_type == 'add' and len(layers_without_output) < config.MAX_LAYERS:
        # Додаємо новий шар
        position = random.randint(0, len(layers_without_output))
        
        # Визначаємо чи після flatten
        has_flatten = any(l.layer_type == 'flatten' for l in layers_without_output[:position])
        
        if has_flatten:
            layer_type = random.choice(['dense', 'dropout', 'batch_norm'])
        else:
            layer_type = random.choice(['conv2d', 'maxpool', 'dropout', 'batch_norm', 'flatten'])
        
        if layer_type == 'conv2d':
            filters = 2 ** int(random.uniform(4, 7))
            kernel_size = random.choice(config.KERNEL_SIZES)
            activation = random.choice(config.ACTIVATION_FUNCTIONS)
            new_layer = Layer('conv2d', filters=filters, kernel_size=kernel_size, activation=activation)
        elif layer_type == 'maxpool':
            pool_size = random.choice(config.POOL_SIZES)
            new_layer = Layer('maxpool', pool_size=pool_size)
        elif layer_type == 'flatten':
            new_layer = Layer('flatten')
        elif layer_type == 'dense':
            neurons = 2 ** int(random.uniform(4, 9))
            activation = random.choice(config.ACTIVATION_FUNCTIONS)
            new_layer = Layer('dense', neurons=neurons, activation=activation)
        elif layer_type == 'dropout':
            rate = random.uniform(*config.DROPOUT_RATE_RANGE)
            new_layer = Layer('dropout', rate=rate)
        else:  # batch_norm
            new_layer = Layer('batch_norm')
        
        layers_without_output.insert(position, new_layer)
    
    elif mutation_type == 'remove' and len(layers_without_output) > config.MIN_LAYERS:
        # Видаляємо випадковий шар (крім flatten)
        removable = [i for i, l in enumerate(layers_without_output) if l.layer_type != 'flatten']
        if removable:
            position = random.choice(removable)
            layers_without_output.pop(position)
    
    elif mutation_type == 'modify' and len(layers_without_output) > 0:
        # Змінюємо параметри випадкового шару
        position = random.randint(0, len(layers_without_output) - 1)
        layer = layers_without_output[position]
        
        if layer.layer_type == 'conv2d':
            if random.random() < 0.5:
                layer.filters = 2 ** int(random.uniform(4, 7))
            else:
                layer.kernel_size = random.choice(config.KERNEL_SIZES)
        
        elif layer.layer_type == 'dense':
            if random.random() < 0.5:
                layer.neurons = 2 ** int(random.uniform(4, 9))
            else:
                layer.activation = random.choice(config.ACTIVATION_FUNCTIONS)
        
        elif layer.layer_type == 'dropout':
            layer.rate = random.uniform(*config.DROPOUT_RATE_RANGE)
        
        elif layer.layer_type == 'maxpool':
            layer.pool_size = random.choice(config.POOL_SIZES)
    
    # Збираємо мережу назад
    chromosome.layers = layers_without_output + [output_layer]


def mutate_parameters(chromosome: Chromosome) -> None:
    """Мутація гіперпараметрів"""
    mutation_choice = random.choice(['lr', 'batch', 'optimizer'])
    
    if mutation_choice == 'lr':
        # Мутація learning rate (невелика зміна або повна заміна)
        if random.random() < 0.5:
            # Невелика зміна
            chromosome.learning_rate *= random.uniform(0.5, 2.0)
            chromosome.learning_rate = max(config.LEARNING_RATE_RANGE[0],
                                          min(config.LEARNING_RATE_RANGE[1],
                                              chromosome.learning_rate))
        else:
            # Повна заміна
            chromosome.learning_rate = random.uniform(*config.LEARNING_RATE_RANGE)
    
    elif mutation_choice == 'batch':
        chromosome.batch_size = random.choice([16, 32])  # Обмежено для GPU L4
    
    elif mutation_choice == 'optimizer':
        chromosome.optimizer = random.choice(config.OPTIMIZERS)


def mutate(chromosome: Chromosome) -> Chromosome:
    """
    Загальна мутація: структура або параметри
    Повертає мутовану хромосому (або оригінал якщо мутація невалідна)
    """
    mutated = copy.deepcopy(chromosome)
    
    if random.random() < 0.5:
        mutate_structure(mutated)
        # Перевіряємо валідність після структурної мутації
        if not mutated.validate_architecture():
            # Якщо невалідна - повертаємо оригінал без мутації
            return chromosome
    else:
        mutate_parameters(mutated)
    
    # Скидаємо фітнес, бо хромосома змінилась
    mutated.fitness = 0.0
    mutated.trained = False
    
    return mutated
