#!/usr/bin/env python
"""Verification script to check all dependencies and files."""

import sys
from pathlib import Path

def check_files():
    """Check that all required files exist."""
    required_files = [
        "ml_pipeline.py",
        "train_models.py",
        "app.py",
        "requirements.txt",
        "README.md",
    ]
    
    print("Checking required files...")
    all_present = True
    for f in required_files:
        if Path(f).exists():
            print(f"  [OK] {f}")
        else:
            print(f"  [ERROR] {f} not found")
            all_present = False
    
    return all_present


def check_imports():
    """Check that key imports are available."""
    print("\nChecking Python environment...")
    
    required_packages = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("datasets", "Datasets"),
        ("sklearn", "Scikit-learn"),
        ("numpy", "NumPy"),
        ("streamlit", "Streamlit"),
        ("nltk", "NLTK"),
    ]
    
    all_available = True
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  [OK] {name}")
        except ImportError:
            print(f"  [ERROR] {name} not installed")
            all_available = False
    
    return all_available


def check_models():
    """Check if models are trained."""
    print("\nChecking trained models...")
    models_dir = Path("models")
    
    if not models_dir.exists():
        print("  [WARNING] models/ directory not found")
        print("  Run: python train_models.py")
        return False
    
    nli_path = models_dir / "nli_model"
    artifacts_path = models_dir / "pipeline_artifacts.pkl"
    
    if nli_path.exists():
        print(f"  [OK] NLI model found")
    else:
        print(f"  [ERROR] NLI model not found")
        return False
    
    if artifacts_path.exists():
        print(f"  [OK] Pipeline artifacts found")
    else:
        print(f"  [ERROR] Pipeline artifacts not found")
        return False
    
    return True


def main():
    """Run all checks."""
    print("=" * 60)
    print("HALLUCINATION DETECTION SYSTEM - VERIFICATION")
    print("=" * 60)
    print()
    
    files_ok = check_files()
    imports_ok = check_imports()
    
    print()
    print("=" * 60)
    
    if files_ok and imports_ok:
        print("Files and dependencies: OK")
        
        models_ok = check_models()
        
        if models_ok:
            print("\nAll checks passed! Run: streamlit run app.py")
            return 0
        else:
            print("\nModels not trained. Run: python train_models.py")
            return 0
    else:
        print("Some issues detected. Please fix above errors.")
        if not imports_ok:
            print("\nInstall dependencies: pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())
