# genetic_algorithm.py - Feature Selection using Genetic Algorithm

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import random

class GeneticAlgorithm:
    """
    Simple Genetic Algorithm for selecting best features
    
    Think of it like evolution:
    - Create random combinations of features (population)
    - Test which combinations work best (fitness)
    - Keep the best ones (selection)
    - Mix them together (crossover)
    - Randomly change some (mutation)
    - Repeat for several generations
    """
    
    def __init__(self, n_features, population_size=20, generations=30, 
                 mutation_rate=0.1, crossover_rate=0.8):
        """
        n_features: Total number of features available
        population_size: How many feature combinations to test
        generations: How many times to evolve
        mutation_rate: Chance of random change (0.1 = 10%)
        crossover_rate: Chance of mixing combinations (0.8 = 80%)
        """
        self.n_features = n_features
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.best_fitness_history = []
        
    def create_individual(self):
        """
        Create one random combination of features
        Example: [1, 0, 1, 0, 1] means use feature 0, 2, and 4
        """
        return [random.randint(0, 1) for _ in range(self.n_features)]
    
    def create_population(self):
        """
        Create initial population (many random feature combinations)
        """
        return [self.create_individual() for _ in range(self.population_size)]
    
    def calculate_fitness(self, individual, X_train, X_test, y_train, y_test):
        """
        Test how good a feature combination is
        Returns: Accuracy score (0 to 1)
        
        Higher accuracy = better fitness = better feature combination
        """
        # Get selected features (where individual has 1)
        selected_features = [i for i, gene in enumerate(individual) if gene == 1]
        
        # Need at least 2 features to train
        if len(selected_features) < 2:
            return 0.0
        
        # Train Random Forest with selected features
        X_train_selected = X_train[:, selected_features]
        X_test_selected = X_test[:, selected_features]
        
        # Simple Random Forest model
        model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X_train_selected, y_train)
        
        # Test accuracy
        predictions = model.predict(X_test_selected)
        accuracy = accuracy_score(y_test, predictions)
        
        return accuracy
    
    def selection(self, population, fitness_scores):
        """
        Select best individuals for next generation
        Like "survival of the fittest"
        """
        # Sort by fitness (best first)
        sorted_pop = [x for _, x in sorted(zip(fitness_scores, population), 
                                          key=lambda pair: pair[0], reverse=True)]
        
        # Keep top 50%
        n_selected = self.population_size // 2
        return sorted_pop[:n_selected]
    
    def crossover(self, parent1, parent2):
        """
        Mix two good combinations to create a new one
        Like genes from mother and father
        """
        if random.random() > self.crossover_rate:
            return parent1.copy()
        
        # Choose random crossover point
        point = random.randint(1, self.n_features - 1)
        
        # Create child: first half from parent1, second half from parent2
        child = parent1[:point] + parent2[point:]
        return child
    
    def mutation(self, individual):
        """
        Randomly flip some genes (0 to 1, or 1 to 0)
        This adds variety and prevents getting stuck
        """
        mutated = individual.copy()
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                mutated[i] = 1 - mutated[i]  # Flip 0 to 1, or 1 to 0
        return mutated
    
    def evolve(self, X_train, X_test, y_train, y_test, feature_names):
        """
        Main evolution loop
        """
        print("\n" + "="*50)
        print("STARTING GENETIC ALGORITHM")
        print("="*50)
        print(f"Population size: {self.population_size}")
        print(f"Generations: {self.generations}")
        print(f"Total features available: {self.n_features}")
        print(f"Feature names: {feature_names}")
        print("="*50 + "\n")
        
        # Create initial random population
        population = self.create_population()
        best_individual = None
        best_fitness = 0
        
        # Evolution loop
        for generation in range(self.generations):
            print(f"Generation {generation + 1}/{self.generations}")
            
            # Calculate fitness for each individual
            fitness_scores = []
            for individual in population:
                fitness = self.calculate_fitness(individual, X_train, X_test, y_train, y_test)
                fitness_scores.append(fitness)
            
            # Track best solution
            max_fitness = max(fitness_scores)
            max_idx = fitness_scores.index(max_fitness)
            
            if max_fitness > best_fitness:
                best_fitness = max_fitness
                best_individual = population[max_idx]
            
            self.best_fitness_history.append(best_fitness)
            
            # Show progress
            n_selected = sum(best_individual)
            print(f"  Best fitness: {best_fitness:.4f} ({best_fitness*100:.2f}% accuracy)")
            print(f"  Features selected: {n_selected}/{self.n_features}")
            
            # Selection
            selected = self.selection(population, fitness_scores)
            
            # Create new population
            new_population = selected.copy()  # Keep the best
            
            # Fill rest with children
            while len(new_population) < self.population_size:
                parent1 = random.choice(selected)
                parent2 = random.choice(selected)
                child = self.crossover(parent1, parent2)
                child = self.mutation(child)
                new_population.append(child)
            
            population = new_population
            print()
        
        # Show final results
        print("\n" + "="*50)
        print("GENETIC ALGORITHM COMPLETE!")
        print("="*50)
        print(f"Best accuracy achieved: {best_fitness:.4f} ({best_fitness*100:.2f}%)")
        
        selected_idx = [i for i, gene in enumerate(best_individual) if gene == 1]
        selected_names = [feature_names[i] for i in selected_idx]
        
        print(f"\nBest features selected ({len(selected_names)} out of {self.n_features}):")
        for name in selected_names:
            print(f"  ✓ {name}")
        
        return best_individual, best_fitness, selected_names


def run_ga_feature_selection(csv_file):
    """
    Main function to run feature selection
    """
    print("Loading processed data...")
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    
    # Separate features and target
    feature_columns = [col for col in df.columns if col not in 
                      ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 
                       'Stock Splits', 'Target']]
    
    X = df[feature_columns].values
    y = df['Target'].values
    
    print(f"Total samples: {len(X)}")
    print(f"Total features: {len(feature_columns)}")
    print(f"UP days: {sum(y)}, DOWN days: {len(y) - sum(y)}")
    
    # Split data: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Run Genetic Algorithm
    ga = GeneticAlgorithm(
        n_features=len(feature_columns),
        population_size=20,
        generations=30,
        mutation_rate=0.1,
        crossover_rate=0.8
    )
    
    best_individual, best_fitness, selected_features = ga.evolve(
        X_train, X_test, y_train, y_test, feature_columns
    )
    
    # Save results
    results = {
        'best_features': selected_features,
        'best_accuracy': best_fitness,
        'all_features': feature_columns
    }
    
    import pickle
    with open('data/ga_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("\n✅ Results saved to: data/ga_results.pkl")
    
    return selected_features, best_fitness


# Run the GA
if __name__ == "__main__":
    selected_features, accuracy = run_ga_feature_selection('data/AAPL_data_with_features.csv')
    
    print("\n" + "="*50)
    print("NEXT STEP: Train Random Forest with selected features!")
    print("="*50)