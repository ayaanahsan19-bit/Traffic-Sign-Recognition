"""Command Line Interface for the Traffic Sign Recognition system.

This module provides a comprehensive CLI for training, evaluation,
inference, and system management operations.
"""

import argparse
import sys
import json
from pathlib import Path
from typing import Optional, Dict, Any

from .config import get_config, reload_config
from .training_pipeline import train_model, compare_models
from .evaluation_pipeline import evaluate_model
from .dataset import get_dataset_manager
from .data_validation import validate_dataset
from .experiment_tracking import get_experiment_tracker
from .logger import get_logger, setup_logging
from .reproducibility import setup_reproducibility


def setup_cli_logging(verbose: bool = False) -> None:
    """Setup logging for CLI operations.
    
    Args:
        verbose: Whether to enable verbose logging.
    """
    level = "DEBUG" if verbose else "INFO"
    setup_logging(level=level)


def validate_command(args) -> None:
    """Handle dataset validation command.
    
    Args:
        args: Command line arguments.
    """
    logger = get_logger(__name__)
    logger.info("Starting dataset validation")
    
    try:
        # Validate dataset
        validation_results = validate_dataset(
            dataset_path=args.dataset_path,
            sample_size=args.sample_size
        )
        
        # Print results
        print("\n=== Dataset Validation Results ===")
        print(f"Overall Valid: {validation_results['overall_valid']}")
        print(f"Structure Valid: {validation_results['structure_valid']}")
        print(f"CSV Valid: {validation_results['csv_valid']}")
        print(f"Images Valid: {validation_results['images_valid']}")
        
        if validation_results['issues']:
            print(f"\nIssues Found: {len(validation_results['issues'])}")
            for issue in validation_results['issues'][:10]:  # Show first 10
                print(f"  - {issue}")
            if len(validation_results['issues']) > 10:
                print(f"  ... and {len(validation_results['issues']) - 10} more issues")
        
        # Print statistics
        if validation_results['statistics']:
            print(f"\nStatistics:")
            for key, value in validation_results['statistics'].items():
                print(f"  {key}: {value}")
        
        # Save results if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(validation_results, f, indent=2, default=str)
            print(f"\nResults saved to: {args.output}")
        
        # Exit with appropriate code
        sys.exit(0 if validation_results['overall_valid'] else 1)
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        sys.exit(1)


def train_command(args) -> None:
    """Handle model training command.
    
    Args:
        args: Command line arguments.
    """
    logger = get_logger(__name__)
    logger.info(f"Starting model training: {args.model_type}")
    
    try:
        # Setup reproducibility
        setup_reproducibility(args.seed)
        
        # Prepare config overrides
        config_overrides = {}
        if args.epochs:
            config_overrides["training"] = {"epochs": args.epochs}
        if args.batch_size:
            config_overrides["data"] = {"batch_size": args.batch_size}
        
        # Train model
        training_results = train_model(
            model_type=args.model_type,
            experiment_name=args.experiment_name,
            config_overrides=config_overrides
        )
        
        # Print results
        print("\n=== Training Results ===")
        print(f"Model Type: {training_results['model_type']}")
        print(f"Training Time: {training_results['training_time']:.2f} seconds")
        
        if training_results['evaluation_results']:
            eval_results = training_results['evaluation_results']
            print(f"Test Accuracy: {eval_results.get('accuracy', 'N/A'):.4f}")
            print(f"Test Loss: {eval_results.get('loss', 'N/A'):.4f}")
        
        print(f"Best Model Saved: {training_results['best_model_path']}")
        
        # Save results if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(training_results, f, indent=2, default=str)
            print(f"Results saved to: {args.output}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)


def evaluate_command(args) -> None:
    """Handle model evaluation command.
    
    Args:
        args: Command line arguments.
    """
    logger = get_logger(__name__)
    logger.info(f"Starting model evaluation: {args.model_path}")
    
    try:
        # Evaluate model
        evaluation_results = evaluate_model(
            model_path=args.model_path,
            model_type=args.model_type
        )
        
        # Print results
        print("\n=== Evaluation Results ===")
        
        if 'basic_metrics' in evaluation_results:
            basic_metrics = evaluation_results['basic_metrics']
            print(f"Accuracy: {basic_metrics.get('accuracy', 'N/A'):.4f}")
            print(f"Precision (Macro): {basic_metrics.get('precision_macro', 'N/A'):.4f}")
            print(f"Recall (Macro): {basic_metrics.get('recall_macro', 'N/A'):.4f}")
            print(f"F1 Score (Macro): {basic_metrics.get('f1_macro', 'N/A'):.4f}")
        
        if 'inference_speed' in evaluation_results:
            speed_metrics = evaluation_results['inference_speed']
            print(f"Inference Speed: {speed_metrics.get('images_per_second', 'N/A'):.2f} images/sec")
        
        if 'misclassification_analysis' in evaluation_results:
            misclass = evaluation_results['misclassification_analysis']
            print(f"Misclassification Rate: {misclass.get('misclassification_rate', 'N/A'):.4f}")
        
        # Save results if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(evaluation_results, f, indent=2, default=str)
            print(f"Results saved to: {args.output}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


def compare_command(args) -> None:
    """Handle model comparison command.
    
    Args:
        args: Command line arguments.
    """
    logger = get_logger(__name__)
    logger.info("Starting model comparison")
    
    try:
        # Compare models
        comparison_results = compare_models(
            model_types=args.models,
            experiment_name=args.experiment_name
        )
        
        # Print results
        print("\n=== Model Comparison Results ===")
        
        for model_type, results in comparison_results.items():
            print(f"\n{model_type}:")
            if 'error' in results:
                print(f"  Error: {results['error']}")
            else:
                if 'evaluation_results' in results:
                    eval_results = results['evaluation_results']
                    print(f"  Accuracy: {eval_results.get('accuracy', 'N/A'):.4f}")
                    print(f"  Training Time: {results.get('training_time', 'N/A'):.2f}s")
                if 'model_info' in results:
                    model_info = results['model_info']
                    print(f"  Parameters: {model_info.get('total_parameters', 'N/A'):,}")
        
        # Save results if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(comparison_results, f, indent=2, default=str)
            print(f"Results saved to: {args.output}")
        
    except Exception as e:
        logger.error(f"Comparison failed: {e}")
        sys.exit(1)


def info_command(args) -> None:
    """Handle system info command.
    
    Args:
        args: Command line arguments.
    """
    logger = get_logger(__name__)
    
    try:
        # Get configuration
        config = get_config()
        
        # Get dataset info
        dataset_manager = get_dataset_manager()
        dataset_info = dataset_manager.get_dataset_info()
        
        # Print system information
        print("\n=== Traffic Sign Recognition System Info ===")
        
        print(f"\nConfiguration:")
        print(f"  Dataset Path: {config.data.raw_path}")
        print(f"  Image Size: {config.data.image_size}")
        print(f"  Batch Size: {config.data.batch_size}")
        print(f"  Number of Classes: {config.data.num_classes}")
        print(f"  Training Epochs: {config.training.epochs}")
        
        print(f"\nDataset Information:")
        if 'splits' in dataset_info:
            for split, info in dataset_info['splits'].items():
                print(f"  {split.capitalize()}: {info.get('total_samples', 'N/A')} samples")
        
        # Get experiment info
        if args.experiments:
            experiment_tracker = get_experiment_tracker("info_command")
            experiment_summary = experiment_tracker.create_experiment_summary()
            
            print(f"\nExperiment Information:")
            print(f"  Total Runs: {experiment_summary.get('total_runs', 0)}")
            print(f"  Experiment ID: {experiment_summary.get('experiment_id', 'N/A')}")
        
        # Get model registry info
        from .experiment_tracking import ModelRegistry
        registry = ModelRegistry()
        models = registry.get_model_versions()
        
        print(f"\nModel Registry:")
        print(f"  Registered Models: {len(models)}")
        if models:
            latest_model = models[0]  # Most recent
            print(f"  Latest Model: {latest_model.get('version', 'N/A')}")
            print(f"  Registered: {latest_model.get('registered_at', 'N/A')}")
        
    except Exception as e:
        logger.error(f"Info command failed: {e}")
        sys.exit(1)


def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser.
    
    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Traffic Sign Recognition System CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate dataset
  python -m src.cli validate --dataset-path data/raw/GTSRB
  
  # Train custom CNN
  python -m src.cli train --model-type custom_cnn --epochs 50
  
  # Train transfer learning model
  python -m src.cli train --model-type transfer_learning --experiment-name exp_001
  
  # Evaluate model
  python -m src.cli evaluate --model-path models/best_model.h5 --model-type custom_cnn
  
  # Compare models
  python -m src.cli compare --models custom_cnn transfer_learning
  
  # Get system info
  python -m src.cli info --experiments
        """
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        help="Path to configuration file"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate dataset")
    validate_parser.add_argument("--dataset-path", type=str, help="Dataset path")
    validate_parser.add_argument("--sample-size", type=int, help="Number of images to validate")
    validate_parser.add_argument("--output", "-o", type=str, help="Output file for results")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument("--model-type", choices=["custom_cnn", "transfer_learning"], 
                             default="custom_cnn", help="Model type to train")
    train_parser.add_argument("--epochs", type=int, help="Number of training epochs")
    train_parser.add_argument("--batch-size", type=int, help="Batch size")
    train_parser.add_argument("--experiment-name", type=str, help="MLflow experiment name")
    train_parser.add_argument("--seed", type=int, help="Random seed")
    train_parser.add_argument("--output", "-o", type=str, help="Output file for results")
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate model")
    evaluate_parser.add_argument("--model-path", type=str, required=True, help="Path to trained model")
    evaluate_parser.add_argument("--model-type", choices=["custom_cnn", "transfer_learning"],
                                required=True, help="Model type")
    evaluate_parser.add_argument("--output", "-o", type=str, help="Output file for results")
    
    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare models")
    compare_parser.add_argument("--models", nargs="+", 
                               choices=["custom_cnn", "transfer_learning"],
                               default=["custom_cnn", "transfer_learning"],
                               help="Models to compare")
    compare_parser.add_argument("--experiment-name", type=str, default="model_comparison",
                               help="MLflow experiment name")
    compare_parser.add_argument("--output", "-o", type=str, help="Output file for results")
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Show system information")
    info_parser.add_argument("--experiments", action="store_true", help="Include experiment info")
    
    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Setup logging
    setup_cli_logging(args.verbose)
    
    # Load custom config if provided
    if args.config:
        reload_config(args.config)
    
    # Handle commands
    if args.command == "validate":
        validate_command(args)
    elif args.command == "train":
        train_command(args)
    elif args.command == "evaluate":
        evaluate_command(args)
    elif args.command == "compare":
        compare_command(args)
    elif args.command == "info":
        info_command(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
