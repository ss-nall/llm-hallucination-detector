"""Training script for hallucination detection system.

Trains both the NLI model and hallucination classifier, then saves artifacts to disk.
Run this script once to train models before starting the app.

Usage:
    python train_models.py
"""

from __future__ import annotations

from pathlib import Path
import argparse

from ml_pipeline import (
    FEATURE_COLUMNS,
    TrainingConfig,
    save_models,
    train_hallucination_classifier,
    train_nli_model,
)


def main() -> None:
    """Main training pipeline."""
    # Parse optional command-line overrides
    parser = argparse.ArgumentParser(description="Train hallucination detection models")
    parser.add_argument("--sample-size", type=int, help="cap on TruthfulQA samples")
    parser.add_argument("--max-length", type=int, help="max token length for NLI model")
    parser.add_argument("--batch-size", type=int, help="training batch size")
    parser.add_argument("--learning-rate", type=float, help="optimizer LR")
    parser.add_argument("--epochs", type=int, help="number of NLI training epochs")
    parser.add_argument("--retrieval-top-k", type=int, help="evidence retrieval top-k")
    parser.add_argument("--models-dir", type=str, help="directory to save models")
    args = parser.parse_args()

    # Configuration with defaults, overridden by CLI args if provided
    config = TrainingConfig(
        model_name="distilbert-base-uncased",
        sample_size=args.sample_size or 5000,
        max_length=args.max_length or 256,
        batch_size=args.batch_size or 32,
        learning_rate=args.learning_rate or 2e-5,
        num_epochs=args.epochs or 3,
        classifier_test_size=0.2,
        random_state=42,
        retrieval_top_k=args.retrieval_top_k or 5,
        models_dir=args.models_dir or "models",
    )

    print("Configuration:", config)

    print("=" * 70)
    print("HALLUCINATION DETECTION SYSTEM - TRAINING PIPELINE")
    print("=" * 70)
    print()

    # Stage 1: Train NLI model
    print("STAGE 1: Training NLI Model")
    print("-" * 70)
    print(f"Model: {config.model_name}")
    print(f"Dataset: TruthfulQA (generation split)")
    print(f"Sample size: {config.sample_size} (with dynamic capping)")
    print(f"Epochs: {config.num_epochs}")
    print(f"Batch size: {config.batch_size}")
    print()

    nli_model, tokenizer, nli_validation_accuracy = train_nli_model(config)
    print()
    print(f"NLI Validation Accuracy: {nli_validation_accuracy:.4f}")
    print()

    # Stage 2: Train hallucination classifier
    print("STAGE 2: Training Hallucination Classifier")
    print("-" * 70)
    print(f"Classifier: LogisticRegression (balanced class weights)")
    print()

    classifier, vectorizer, evidence_corpus, classifier_metrics = train_hallucination_classifier(
        config=config,
        nli_model=nli_model,
        tokenizer=tokenizer,
    )
    print()

    # Save models
    print("SAVING MODELS")
    print("-" * 70)

    metrics = {
        "nli_validation_accuracy": float(nli_validation_accuracy),
        "classifier": classifier_metrics,
    }

    model_dir = Path(config.models_dir)
    save_models(
        model_dir=str(model_dir),
        nli_model=nli_model,
        tokenizer=tokenizer,
        vectorizer=vectorizer,
        evidence_corpus=evidence_corpus,
        classifier=classifier,
        metrics=metrics,
        feature_order=FEATURE_COLUMNS,
        config=config,
    )

    print()
    print("=" * 70)
    print("TRAINING COMPLETE - FINAL METRICS")
    print("=" * 70)
    print()
    print("NLI Model:")
    print(f"  Validation Accuracy: {metrics['nli_validation_accuracy']:.4f}")
    print()
    print("Hallucination Classifier:")
    print(f"  Accuracy:           {classifier_metrics['accuracy']:.4f}")
    print(f"  Precision:          {classifier_metrics['precision']:.4f}")
    print(f"  Recall:             {classifier_metrics['recall']:.4f}")
    print(f"  F1 Score:           {classifier_metrics['f1']:.4f}")
    print()
    print(f"Models saved to: {model_dir.resolve()}")
    print()
    print("Next: streamlit run app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
