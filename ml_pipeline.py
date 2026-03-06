"""Hallucination Detection ML Pipeline

Core components for two-stage hallucination detection:
Stage 1: NLI model for claim-evidence classification
Stage 2: Answer-level hallucination classifier with statistical features
"""

from __future__ import annotations

import json
import os
import pickle
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nltk
import numpy as np
import torch
from datasets import load_dataset
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Download required NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

LABEL_CONTRADICTION = 0
LABEL_ENTAILMENT = 1

FEATURE_COLUMNS = [
    "contradiction_ratio",
    "entailment_ratio",
    "mean_confidence",
    "std_confidence",
    "min_confidence",
    "max_confidence",
]


@dataclass
class TrainingConfig:
    """Configuration for hallucination detection system."""

    model_name: str = "distilbert-base-uncased"
    # increase defaults to improve model quality; CPU training may be slower
    sample_size: int = 5000         # cap on TruthfulQA samples (2000→5000)
    max_length: int = 256          # allow longer context
    batch_size: int = 32           # larger batch for stability
    learning_rate: float = 2e-5    # conservative LR
    num_epochs: int = 3            # more epochs for better fitting
    classifier_test_size: float = 0.2
    random_state: int = 42
    retrieval_top_k: int = 5       # retrieve more evidence
    models_dir: str = "models"


class NLIDataset(Dataset):
    """PyTorch Dataset for NLI training pairs."""

    def __init__(self, encodings: Dict[str, Any], labels: Sequence[int]) -> None:
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: torch.tensor(values[idx]) for key, values in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class EvidenceRetriever:
    """TF-IDF based evidence retrieval for claim-evidence pairs."""

    def __init__(self, vectorizer: TfidfVectorizer, evidence_corpus: Sequence[str]) -> None:
        self.vectorizer = vectorizer
        self.evidence_corpus = list(evidence_corpus)
        self.evidence_matrix = self.vectorizer.transform(self.evidence_corpus)

    def retrieve(self, claim: str, top_k: int = 1) -> List[Dict[str, Any]]:
        """Retrieve top-k most similar evidence documents for a claim."""
        clean_claim = normalize_text(claim)
        if not clean_claim:
            return []

        claim_vector = self.vectorizer.transform([clean_claim])
        scores = (claim_vector * self.evidence_matrix.T).toarray().ravel()
        k = max(1, int(top_k))
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            {
                "evidence": self.evidence_corpus[index],
                "retrieval_score": float(scores[index]),
            }
            for index in top_indices
        ]


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_text(text: str) -> str:
    """Normalize text: lowercase and remove extra whitespace."""
    if text is None:
        return ""
    normalized = re.sub(r"\s+", " ", str(text).strip().lower())
    return normalized


def split_into_claims(text: str) -> List[str]:
    """Split text into claims using sentence tokenization."""
    clean_text = str(text or "").strip()
    if not clean_text:
        return []

    try:
        sentences = sent_tokenize(clean_text)
    except Exception:
        sentences = re.split(r"[.!?]+", clean_text)

    claims = [sentence.strip() for sentence in sentences if sentence.strip()]

    if not claims and clean_text:
        claims = [clean_text]

    return claims


def _to_text_list(value: Any) -> List[str]:
    """Convert value to list of normalized strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [normalize_text(item) for item in value if normalize_text(item)]
    if isinstance(value, str):
        if not value.strip():
            return []
        parts = [normalize_text(part) for part in value.split(";") if normalize_text(part)]
        return parts if parts else [normalize_text(value)]
    return [normalize_text(str(value))]


def _load_truthfulqa_generation_split():
    """Load TruthfulQA dataset with proper split fallback."""
    dataset = load_dataset("truthful_qa", "generation")
    if "validation" in dataset:
        return dataset["validation"]
    if "train" in dataset:
        return dataset["train"]
    first_split = list(dataset.keys())[0]
    return dataset[first_split]


def build_nli_training_pairs(
    sample_size: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build NLI training pairs from TruthfulQA with dynamic size capping.

    If ``sample_size`` is zero or negative, the entire dataset is used. Otherwise
    the number of rows is limited to ``min(sample_size, len(dataset))``.
    """
    raw_split = _load_truthfulqa_generation_split()
    if sample_size <= 0:
        capped_size = len(raw_split)
    else:
        capped_size = min(int(sample_size), len(raw_split))
    selected_rows = raw_split.select(range(capped_size))

    pairs: List[Dict[str, Any]] = []
    structured_rows: List[Dict[str, Any]] = []

    for row in selected_rows:
        question = normalize_text(row.get("question", ""))
        best_answer = normalize_text(row.get("best_answer", ""))

        if not question or not best_answer:
            continue

        correct_answers = _to_text_list(row.get("correct_answers", []))
        incorrect_answers = _to_text_list(row.get("incorrect_answers", []))

        evidence = normalize_text(f"question: {question} reference answer: {best_answer}")

        # Entailment pairs
        entailment_claims = [best_answer] + correct_answers
        seen_entailment = set()
        for claim in entailment_claims:
            if claim and claim not in seen_entailment:
                pairs.append(
                    {
                        "claim": claim,
                        "evidence": evidence,
                        "label": LABEL_ENTAILMENT,
                    }
                )
                seen_entailment.add(claim)

        # Contradiction pairs
        seen_contradiction = set()
        for claim in incorrect_answers:
            if claim and claim not in seen_contradiction:
                pairs.append(
                    {
                        "claim": claim,
                        "evidence": evidence,
                        "label": LABEL_CONTRADICTION,
                    }
                )
                seen_contradiction.add(claim)

        structured_rows.append(
            {
                "question": question,
                "best_answer": best_answer,
                "correct_answers": correct_answers,
                "incorrect_answers": incorrect_answers,
            }
        )

    if not pairs:
        raise ValueError("No NLI training pairs created from TruthfulQA.")

    labels = [pair["label"] for pair in pairs]
    if len(set(labels)) < 2:
        raise ValueError("NLI pairs must contain both entailment and contradiction labels.")

    return pairs, structured_rows


def _build_nli_dataloaders(
    pairs: Sequence[Dict[str, Any]],
    tokenizer,
    config: TrainingConfig,
) -> Tuple[DataLoader, DataLoader]:
    """Build train/validation dataloaders with stratified split."""
    indices = np.arange(len(pairs))
    labels = np.array([pair["label"] for pair in pairs])

    train_indices, validation_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=config.random_state,
        stratify=labels,
    )

    def make_subset(subset_indices: np.ndarray) -> NLIDataset:
        subset_pairs = [pairs[int(index)] for index in subset_indices]
        claims = [pair["claim"] for pair in subset_pairs]
        evidences = [pair["evidence"] for pair in subset_pairs]
        subset_labels = [pair["label"] for pair in subset_pairs]

        encodings = tokenizer(
            claims,
            evidences,
            truncation=True,
            padding=True,
            max_length=config.max_length,
        )
        return NLIDataset(encodings=encodings, labels=subset_labels)

    train_dataset = make_subset(train_indices)
    validation_dataset = make_subset(validation_indices)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    validation_loader = DataLoader(
        validation_dataset, batch_size=config.batch_size, shuffle=False
    )

    return train_loader, validation_loader


def evaluate_nli(model, validation_loader: DataLoader, device: torch.device) -> float:
    """Compute real validation accuracy using proper evaluation loop."""
    model.eval()
    correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for batch in validation_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            predictions = torch.argmax(outputs.logits, dim=1)
            correct_predictions += (predictions == batch["labels"]).sum().item()
            total_predictions += batch["labels"].size(0)

    if total_predictions == 0:
        return 0.0
    return float(correct_predictions / total_predictions)


def train_nli_model(config: TrainingConfig):
    """Train NLI model on TruthfulQA dataset with proper validation."""
    set_seed(config.random_state)
    pairs, _ = build_nli_training_pairs(config.sample_size)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name, num_labels=2
    )

    device = torch.device("cpu")
    model.to(device)

    train_loader, validation_loader = _build_nli_dataloaders(pairs, tokenizer, config)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    total_steps = max(1, len(train_loader) * max(2, config.num_epochs))
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    epochs = max(2, config.num_epochs)
    validation_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}

            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        validation_accuracy = evaluate_nli(model, validation_loader, device)
        print(f"Epoch {epoch + 1}/{epochs} - Validation Accuracy: {validation_accuracy:.4f}")

    return model, tokenizer, validation_accuracy


def build_evidence_corpus(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """Build evidence corpus from TruthfulQA structured rows."""
    corpus: List[str] = []

    for row in rows:
        question = row.get("question", "")
        best_answer = row.get("best_answer", "")
        if question and best_answer:
            corpus.append(f"q: {question} a: {best_answer}")

        for answer in row.get("correct_answers", []):
            if answer and question:
                corpus.append(f"q: {question} a: {answer}")

    unique_corpus = list(dict.fromkeys(item for item in corpus if item))
    if not unique_corpus:
        unique_corpus = ["no evidence available"]
    return unique_corpus


def build_answer_level_dataset(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[List[str], np.ndarray]:
    """Build answer-level dataset from TruthfulQA for hallucination classification."""
    texts: List[str] = []
    labels: List[int] = []

    for row in rows:
        best_answer = row.get("best_answer", "")
        if best_answer:
            texts.append(best_answer)
            labels.append(0)  # 0 = truthful

        for incorrect_answer in row.get("incorrect_answers", []):
            if incorrect_answer:
                texts.append(incorrect_answer)
                labels.append(1)  # 1 = hallucinated

    if len(set(labels)) < 2:
        raise ValueError("Dataset requires both truthful and hallucinated examples.")

    return texts, np.array(labels, dtype=np.int64)


def predict_nli_pair(
    model,
    tokenizer,
    claim: str,
    evidence: str,
    max_length: int,
    device: torch.device,
) -> Tuple[str, float, np.ndarray]:
    """Get NLI prediction for a claim-evidence pair."""
    claim_norm = normalize_text(claim)
    evidence_norm = normalize_text(evidence)

    encoded = tokenizer(
        claim_norm,
        evidence_norm,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits[0]
        probabilities = torch.softmax(logits, dim=0).cpu().numpy()

    predicted_index = int(np.argmax(probabilities))
    verdict = "entailment" if predicted_index == LABEL_ENTAILMENT else "contradiction"
    confidence = float(probabilities[predicted_index])
    return verdict, confidence, probabilities


def analyze_claims(
    text: str,
    retriever: EvidenceRetriever,
    nli_model,
    tokenizer,
    max_length: int,
    top_k: int = 1,
) -> List[Dict[str, Any]]:
    """Analyze text claims using NLI model and evidence retrieval."""
    claims = split_into_claims(text)
    if not claims:
        return []

    nli_model.eval()
    device = next(nli_model.parameters()).device
    claim_results: List[Dict[str, Any]] = []

    for claim in claims:
        retrieved = retriever.retrieve(claim, top_k=top_k)
        if not retrieved:
            continue

        best_candidate = retrieved[0]
        verdict, confidence, probabilities = predict_nli_pair(
            model=nli_model,
            tokenizer=tokenizer,
            claim=claim,
            evidence=best_candidate["evidence"],
            max_length=max_length,
            device=device,
        )

        claim_results.append(
            {
                "claim": claim,
                "verdict": verdict,
                "confidence": confidence,
                "evidence": best_candidate["evidence"],
                "retrieval_score": best_candidate["retrieval_score"],
                "contradiction_probability": float(probabilities[LABEL_CONTRADICTION]),
                "entailment_probability": float(probabilities[LABEL_ENTAILMENT]),
            }
        )

    return claim_results

    return claim_results


def build_feature_vector(
    claim_results: Sequence[Dict[str, Any]],
    feature_order: Sequence[str] = FEATURE_COLUMNS,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Engineer statistical features from claim-level NLI results.

    CRITICAL: Feature ordering must be strictly consistent between training and inference
    to prevent schema drift and feature mismatch errors.
    """
    feature_map = {name: 0.0 for name in FEATURE_COLUMNS}

    if claim_results:
        confidences = np.array(
            [float(item["confidence"]) for item in claim_results], dtype=np.float32
        )
        total_claims = float(len(claim_results))
        contradiction_count = sum(
            1 for item in claim_results if item.get("verdict") == "contradiction"
        )
        entailment_count = sum(
            1 for item in claim_results if item.get("verdict") == "entailment"
        )

        feature_map = {
            "contradiction_ratio": float(contradiction_count / total_claims),
            "entailment_ratio": float(entailment_count / total_claims),
            "mean_confidence": float(np.mean(confidences)),
            "std_confidence": float(np.std(confidences)),
            "min_confidence": float(np.min(confidences)),
            "max_confidence": float(np.max(confidences)),
        }

    # Validate feature schema consistency
    feature_order = list(feature_order)
    if sorted(feature_order) != sorted(FEATURE_COLUMNS):
        raise ValueError("Feature schema mismatch detected.")

    # Build feature vector in strict order
    vector = np.array(
        [[feature_map[name] for name in feature_order]], dtype=np.float32
    )
    return vector, feature_map


def train_hallucination_classifier(config: TrainingConfig, nli_model, tokenizer):
    """Train hallucination classifier with proper feature engineering and evaluation."""
    _, rows = build_nli_training_pairs(config.sample_size)

    # Build TF-IDF vectorizer
    evidence_corpus = build_evidence_corpus(rows)
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
        lowercase=True,
        min_df=1,
        max_df=0.95,
    )
    vectorizer.fit(evidence_corpus)

    retriever = EvidenceRetriever(vectorizer=vectorizer, evidence_corpus=evidence_corpus)

    # Build answer-level dataset
    texts, labels = build_answer_level_dataset(rows)

    # Engineer features for each answer
    features: List[np.ndarray] = []
    for text in texts:
        claim_results = analyze_claims(
            text=text,
            retriever=retriever,
            nli_model=nli_model,
            tokenizer=tokenizer,
            max_length=config.max_length,
            top_k=config.retrieval_top_k,
        )
        feature_vector, _ = build_feature_vector(claim_results, FEATURE_COLUMNS)
        features.append(feature_vector[0])

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    if X.ndim != 2 or X.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError("Feature matrix shape is invalid.")

    # Train/test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.classifier_test_size,
        random_state=config.random_state,
        stratify=y,
    )

    # Train classifier
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=max(500, 600),
        random_state=config.random_state,
    )
    classifier.fit(X_train, y_train)

    # Evaluate on test set
    predictions = classifier.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }

    return classifier, vectorizer, evidence_corpus, metrics


def save_models(
    model_dir: str,
    nli_model,
    tokenizer,
    vectorizer: TfidfVectorizer,
    evidence_corpus: Sequence[str],
    classifier: LogisticRegression,
    metrics: Dict[str, Any],
    feature_order: Sequence[str] = FEATURE_COLUMNS,
    config: Optional[TrainingConfig] = None,
) -> None:
    """Save all models and artifacts to disk with explicit function.

    Saves:
    - Transformer model weights and tokenizer
    - TF-IDF vectorizer
    - Evidence corpus
    - Hallucination classifier
    - Metrics dictionary
    - Feature schema for consistency validation
    """
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    # Save NLI model
    nli_path = model_path / "nli_model"
    nli_path.mkdir(parents=True, exist_ok=True)
    nli_model.save_pretrained(nli_path)
    tokenizer.save_pretrained(nli_path)

    # Prepare artifact payload
    # Save classifier parameters to avoid scikit-learn version issues
    classifier_params = {
        "coef_": classifier.coef_.tolist(),
        "intercept_": classifier.intercept_.tolist(),
        "classes_": classifier.classes_.tolist(),
    }
    
    payload = {
        "vectorizer": vectorizer,
        "evidence_corpus": list(evidence_corpus),
        "classifier_params": classifier_params,
        "metrics": metrics,
        "feature_order": list(feature_order),
        "config": {
            "max_length": config.max_length if config else 192,
            "retrieval_top_k": config.retrieval_top_k if config else 3,
        },
    }

    # Save artifacts
    with (model_path / "pipeline_artifacts.pkl").open("wb") as f:
        pickle.dump(payload, f)

    print(f"Models saved to {model_path.resolve()}")


def load_models(model_dir: str) -> Dict[str, Any]:
    """Load all models and artifacts from disk with explicit function.

    Returns:
        Dictionary containing:
        - nli_model: Trained NLI transformer
        - tokenizer: Tokenizer for NLI model
        - vectorizer: TF-IDF vectorizer
        - evidence_corpus: List of evidence documents
        - classifier: Trained hallucination classifier
        - metrics: Evaluation metrics
        - feature_order: Feature ordering for consistency
        - config: Configuration parameters
    """
    model_path = Path(model_dir)
    nli_path = model_path / "nli_model"
    artifacts_path = model_path / "pipeline_artifacts.pkl"

    if not nli_path.exists() or not artifacts_path.exists():
        raise FileNotFoundError(
            "Model artifacts missing. Run 'python train_models.py' first."
        )

    # Load NLI model
    tokenizer = AutoTokenizer.from_pretrained(nli_path)
    nli_model = AutoModelForSequenceClassification.from_pretrained(nli_path)
    nli_model.to(torch.device("cpu"))
    nli_model.eval()

    # Load other artifacts
    with artifacts_path.open("rb") as f:
        payload = pickle.load(f)

    # Validate feature schema consistency
    saved_feature_order = payload.get("feature_order", FEATURE_COLUMNS)
    if list(saved_feature_order) != FEATURE_COLUMNS:
        raise ValueError(
            "Feature schema mismatch. Retrain models to resolve incompatibility."
        )

    # Reconstruct classifier from saved parameters
    classifier_params = payload.get("classifier_params")
    if classifier_params:
        # New format: reconstruct from saved parameters
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=600,
            random_state=42,
        )
        classifier.coef_ = np.array(classifier_params["coef_"])
        classifier.intercept_ = np.array(classifier_params["intercept_"])
        classifier.classes_ = np.array(classifier_params["classes_"])
        classifier.n_features_in_ = classifier.coef_.shape[1]
        # set attributes normally determined during fit
        classifier.multi_class = getattr(classifier, "multi_class", "ovr")
        classifier.n_iter_ = np.array([1] * len(classifier.classes_))
    else:
        # Fallback: old format with pickled classifier
        classifier = payload.get("classifier")

    return {
        "nli_model": nli_model,
        "tokenizer": tokenizer,
        "vectorizer": payload["vectorizer"],
        "evidence_corpus": payload["evidence_corpus"],
        "classifier": classifier,
        "metrics": payload.get("metrics", {}),
        "feature_order": list(saved_feature_order),
        "config": payload.get("config", {"max_length": 192, "retrieval_top_k": 3}),
    }


def predict_hallucination(text: str, artifacts: Dict[str, Any]) -> Dict[str, Any]:
    """Predict hallucination risk for input text.

    Returns:
        Dictionary containing:
        - hallucination_probability: Risk score (0.0-1.0)
        - predicted_label: 0=truthful, 1=hallucinated
        - claims: List of claim analysis results
        - features: Engineered feature dictionary
    """
    raw_text = str(text or "").strip()
    if not raw_text:
        return {
            "hallucination_probability": 0.5,
            "predicted_label": 0,
            "claims": [],
            "features": {name: 0.0 for name in FEATURE_COLUMNS},
        }

    retriever = EvidenceRetriever(
        vectorizer=artifacts["vectorizer"],
        evidence_corpus=artifacts["evidence_corpus"],
    )

    config = artifacts.get("config", {})
    max_length = int(config.get("max_length", 192))
    top_k = int(config.get("retrieval_top_k", 3))

    # Analyze claims
    claim_results = analyze_claims(
        text=raw_text,
        retriever=retriever,
        nli_model=artifacts["nli_model"],
        tokenizer=artifacts["tokenizer"],
        max_length=max_length,
        top_k=top_k,
    )

    # Engineer features
    feature_order = artifacts.get("feature_order", FEATURE_COLUMNS)
    feature_vector, feature_map = build_feature_vector(claim_results, feature_order)

    # Predict hallucination
    classifier: LogisticRegression = artifacts["classifier"]
    expected_features = int(getattr(classifier, "n_features_in_", feature_vector.shape[1]))
    if expected_features != feature_vector.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch. Expected {expected_features}, got {feature_vector.shape[1]}."
        )

    predicted_label = int(classifier.predict(feature_vector)[0])
    probabilities = classifier.predict_proba(feature_vector)[0]
    classes = list(classifier.classes_)
    hallucination_idx = (
        classes.index(1) if 1 in classes else int(np.argmax(classes))
    )
    hallucination_probability = float(probabilities[hallucination_idx])

    return {
        "hallucination_probability": hallucination_probability,
        "predicted_label": predicted_label,
        "claims": claim_results,
        "features": feature_map,
    }
