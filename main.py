"""
Main file for launching the genetic algorithm NAS
"""

import argparse
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import config
from evolution import EvolutionEngine
import utils


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='🧬 Genetic Algorithm for Neural Architecture Search on Military Vehicles',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode fast           # Fast: 4 models, 3 epochs, 3 generations
  python main.py --mode full           # Full: 8 models, up to 100 epochs, 15 generations
  python main.py --mode fast --generations 10  # Custom number of generations

Output:
  All results are saved in output/ directory:
    - evolution_*.log       Detailed training logs
    - evolution.png         Evolution visualization
    - best_model.json       Best model architecture
    - model_history/        All evaluated models (JSON)
        """
    )
    parser.add_argument('--mode', type=str, required=True, choices=['full', 'fast'],
                       help='Operation mode: full (8 models, up to 100 epochs) or fast (4 models, 5 epochs)')
    parser.add_argument('--generations', type=int, default=None,
                       help='Number of generations (overrides mode default)')
    parser.add_argument('--verbose', action='store_true', default=True,
                       help='Detailed log output (default: enabled)')
    parser.add_argument('--quiet', action='store_true',
                       help='Minimal output (disables verbose)')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from last checkpoint')
    
    # Check if no arguments provided
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        print("\n" + "="*70)
        print("❌ ERROR: --mode parameter is required!")
        print("="*70)
        print("\n💡 Quick start:")
        print("   python main.py --mode fast    # Quick test")
        print("   python main.py --mode full    # Full experiment")
        print("\n📖 For more details see: README.md")
        sys.exit(1)
    
    args = parser.parse_args()
    
    # GPU Diagnostics
    print("=" * 60)
    print("🔧 GPU DIAGNOSTICS")
    print("=" * 60)
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        print(f"TensorFlow version: {tf.__version__}")
        print(f"GPUs available: {len(gpus)}")
        for gpu in gpus:
            print(f"  - {gpu}")
        if len(gpus) > 0:
            print("✅ GPU is available!")
        else:
            print("⚠️  No GPU detected - running on CPU")
    except Exception as e:
        print(f"❌ GPU check failed: {e}")
    print("=" * 60)
    print()
    
    # Update configuration based on mode
    if args.mode == 'fast':
        config.POPULATION_SIZE = 4  # Мінімум для тестів
        config.NUM_GENERATIONS = config.NUM_GENERATIONS_FAST
        config.TRAINING_EPOCHS_FAST = 3  # Ще менше epochs
    else:  # full
        config.POPULATION_SIZE = config.POPULATION_SIZE_FULL
        config.NUM_GENERATIONS = config.NUM_GENERATIONS_FULL
    
    # Override if user specified --generations
    if args.generations is not None:
        config.NUM_GENERATIONS = args.generations
    
    # Determine verbosity level
    verbose = args.verbose and not args.quiet
    
    # Setup output directory
    output_dir = 'output'
    
    if not args.resume:
        # Clean output directory for new run (keep directory itself for Docker mounts)
        import shutil
        if os.path.exists(output_dir):
            print(f"🧹 Cleaning output directory...")
            for item in os.listdir(output_dir):
                item_path = os.path.join(output_dir, item)
                try:
                    if os.path.isfile(item_path) or os.path.islink(item_path):
                        os.unlink(item_path)
                    elif os.path.isdir(item_path):
                        shutil.rmtree(item_path)
                except Exception as e:
                    print(f"⚠️  Failed to delete {item_path}: {e}")
            print(f"✅ Output directory cleaned")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Set number of generations
    if args.generations is not None:
        config.NUM_GENERATIONS = args.generations
    
    # Create evolution engine
    engine = EvolutionEngine(
        mode=args.mode,
        verbose=verbose,
        output_dir=output_dir
    )
    
    # Run evolution
    print(f"\n🧬 Running Genetic Algorithm NAS:")
    print(f"   Generations: {config.NUM_GENERATIONS}")
    print(f"   Population: {config.POPULATION_SIZE}")
    
    population, best_chromosome = engine.run(resume=args.resume)
    
    # Print population diversity
    utils.print_population_diversity(population)
    
    # Save best model
    best_model_path = os.path.join(output_dir, 'best_model.json')
    utils.save_chromosome(best_chromosome, best_model_path)
    
    # Visualize evolution history
    evolution_plot_path = os.path.join(output_dir, 'evolution.png')
    utils.plot_evolution_history(population, evolution_plot_path)
    
    print("\n✅ Work completed!")
    print(f"📁 All results saved in: {output_dir}/")
    print(f"   ├─ best_model.json - Best found model")
    print(f"   ├─ evolution.png - Evolution plot")
    print(f"   ├─ evolution.log - Detailed logs")
    print(f"   └─ model_history/ - All evaluated models")



if __name__ == '__main__':
    main()
