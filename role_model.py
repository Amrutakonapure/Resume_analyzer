import os
import pickle

# Set environment variables BEFORE any numpy/scikit imports to prevent OpenBLAS memory crash
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from train_model import MODEL_PATH

# Try to load the trained model, do NOT auto-train to prevent memory crashes
try:
    if not os.path.exists(MODEL_PATH):
        print(f"Warning: Model {MODEL_PATH} not found. Run 'python train_model.py' to generate it. Falling back to default.")
        ml_pipeline = None
    else:
        with open(MODEL_PATH, "rb") as f:
            ml_pipeline = pickle.load(f)
except Exception as e:
    print(f"Error loading ML model: {e}. Falling back to default.")
    ml_pipeline = None


def predict_role(resume_text):
    """Predicts the single top role using the ML Classifier."""
    roles = predict_roles(resume_text)
    if roles:
        return roles[0]["role"]
    return "Software Developer"


def predict_roles(resume_text):
    """
    Returns a ranked list of top role predictions with confidence scores,
    using the scikit-learn ML model.
    """
    if ml_pipeline is None:
        # Fallback if ML failed to load entirely
        return [{"role": "Software Developer", "confidence": 50, "matched_keywords": []}]

    # The pipeline outputs probabilities for all known classes
    probabilities = ml_pipeline.predict_proba([resume_text])[0]
    classes = ml_pipeline.classes_
    
    role_scores = []
    for role, prob in zip(classes, probabilities):
        confidence = int(prob * 100)
        # Only keep roles with > 0% confidence
        if confidence > 0:
            role_scores.append({
                "role": role,
                "confidence": confidence,
                "matched_keywords": ["(ML Extracted Patterns)"] # ML doesn't use simple keyword matching
            })

    # Sort descending by confidence
    role_scores.sort(key=lambda x: x["confidence"], reverse=True)
    return role_scores[:5]  # top 5 roles