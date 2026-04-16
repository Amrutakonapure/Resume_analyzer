import os
# Prevent OpenBLAS Memory Crash on Windows by limiting threads BEFORE imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_PATH = "role_classifier.pkl"

# Synthetic dataset of keywords and phrases associated with different roles
TRAINING_DATA = [
    # Machine Learning Engineer
    ("machine learning deep learning pytorch tensorflow neural networks nlp artificial intelligence", "Machine Learning Engineer"),
    ("build predictive models computer vision scikit-learn random forest data pipeline", "Machine Learning Engineer"),
    ("python keras deep reinforcement learning model deployment mlops ai", "Machine Learning Engineer"),
    
    # Data Scientist
    ("data science pandas numpy statistical analysis regression r python", "Data Scientist"),
    ("data visualization tableau power bi sql data mining machine learning", "Data Scientist"),
    ("analyze data a/b testing descriptive statistics predictive modeling data wrangling", "Data Scientist"),
    
    # Frontend Developer
    ("react frontend vue angular html css javascript ui reactjs next.js", "Frontend Developer"),
    ("responsive web design css tailwind javascript typescript svelte ui/ux", "Frontend Developer"),
    ("DOM manipulation browser apis frontend performance figma html5 css3", "Frontend Developer"),
    
    # Backend Developer
    ("backend server python django flask fastapi api postgresql rest api", "Backend Developer"),
    ("node.js express java spring boot microservices sql database architecture", "Backend Developer"),
    ("c# .net graphql rest microservices backend integration docker", "Backend Developer"),
    
    # Full Stack Developer
    ("react node.js full stack express mongodb javascript frontend backend database", "Full Stack Developer"),
    ("django react python javascript sql rest api postgresql web development", "Full Stack Developer"),
    ("mern stack web application development html css api integration", "Full Stack Developer"),
    
    # Cloud / DevOps Engineer
    ("aws azure cloud computing kubernetes docker terraform ci/cd jenkins", "Cloud / DevOps Engineer"),
    ("devops linux infrastructure as code github actions pipeline deployment", "Cloud / DevOps Engineer"),
    ("gcp bash scripting sysadmin site reliability engineering sre cloud provisioning", "Cloud / DevOps Engineer"),
    
    # Cybersecurity Analyst
    ("cybersecurity penetration testing ethical hacking security audit infosec encryption", "Cybersecurity Analyst"),
    ("network security vulnerability assessment firewall linux wireshark incident response", "Cybersecurity Analyst"),
    ("malware analysis security operations soc siem threat hunting", "Cybersecurity Analyst"),
    
    # Data Analyst
    ("excel sql power bi tableau data entry data reporting reporting dashboards", "Data Analyst"),
    ("data analysis pivot tables business intelligence metrics kpi tracking", "Data Analyst"),
    
    # Software Developer
    ("java c++ object oriented programming software engineering git data structures algorithms", "Software Developer"),
    ("c c# python design patterns agile scrum software development cycle sdlc", "Software Developer")
]

def train_and_save_model():
    """Trains a TF-IDF + Logistic Regression model on the synthetic dataset and saves it to a pickle file."""
    print("Training ML Role Classifier on synthetic data...")
    
    X_train = [data[0] for data in TRAINING_DATA]
    y_train = [data[1] for data in TRAINING_DATA]
    
    # Create an ML Pipeline: TF-IDF vectorization followed by Logistic Regression
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=200))
    ])
    
    # Train the model
    pipeline.fit(X_train, y_train)
    
    # Evaluate briefly on training data (expect high accuracy since data is small/synthetic)
    acc = pipeline.score(X_train, y_train)
    print(f"Training Complete. Training Accuracy: {acc * 100:.2f}%")
    
    # Save the pipeline to disk
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    
    print(f"Model saved locally to {MODEL_PATH}")
    return pipeline

if __name__ == "__main__":
    train_and_save_model()
