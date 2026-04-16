import os
# Prevent OpenBLAS Memory Crash on Windows by limiting threads BEFORE imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from flask import Flask, render_template, request, jsonify
import re
from pdfminer.high_level import extract_text
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from skills import skills_list, skill_categories
from role_model import predict_role, predict_roles

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load spaCy NLP model (fallback if not downloaded)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Warning: spacy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")
    nlp = None


def extract_text_from_pdf(path):
    return extract_text(path)


def extract_text_from_docx(path):
    doc = Document(path)
    return "\n".join([para.text for para in doc.paragraphs])


def extract_contact_info(text):
    """Extract basic contact indicators from resume text."""
    info = {}
    # Email detection
    email_match = re.search(r'[\w.+-]+@[\w-]+\.[\w.-]+', text)
    info["has_email"] = bool(email_match)
    info["email"] = email_match.group(0) if email_match else None

    # Phone detection
    phone_match = re.search(r'[\+]?[(]?[0-9]{1,4}[)]?[-\s\./0-9]{7,15}', text)
    info["has_phone"] = bool(phone_match)

    # LinkedIn detection
    info["has_linkedin"] = "linkedin" in text.lower()

    # GitHub detection
    info["has_github"] = "github" in text.lower()

    return info


def calculate_resume_strength(text, detected_skills, contact_info):
    """Calculate overall resume strength metrics."""
    strengths = []
    weaknesses = []

    # Word count check
    word_count = len(text.split())
    if word_count < 200:
        weaknesses.append("Resume seems too short. Aim for at least 300-600 words.")
    elif word_count > 1000:
        weaknesses.append("Resume may be too long. Keep it concise, ideally under 2 pages.")
    else:
        strengths.append("Good resume length")

    # Contact info checks
    if contact_info["has_email"]:
        strengths.append("Email address included")
    else:
        weaknesses.append("Add an email address for contact")

    if contact_info["has_phone"]:
        strengths.append("Phone number included")
    else:
        weaknesses.append("Consider adding a phone number")

    if contact_info["has_linkedin"]:
        strengths.append("LinkedIn profile linked")
    else:
        weaknesses.append("Add your LinkedIn profile URL")

    if contact_info["has_github"]:
        strengths.append("GitHub profile linked")
    else:
        weaknesses.append("Consider adding your GitHub profile")

    # Skills check
    if len(detected_skills) >= 8:
        strengths.append(f"Strong skills section ({len(detected_skills)} skills detected)")
    elif len(detected_skills) >= 4:
        strengths.append(f"Decent skills section ({len(detected_skills)} skills)")
    else:
        weaknesses.append("Add more relevant technical skills")

    # Section detection
    sections = ["experience", "education", "project", "certification", "achievement", "objective", "summary"]
    found_sections = [s for s in sections if s in text.lower()]
    if len(found_sections) >= 3:
        strengths.append(f"Well-structured with key sections ({', '.join(found_sections)})")
    else:
        weaknesses.append("Add standard sections: Experience, Education, Projects")

    # Action verbs check
    action_verbs = ["developed", "managed", "created", "designed", "implemented",
                    "built", "led", "improved", "achieved", "launched", "optimized"]
    found_verbs = [v for v in action_verbs if v in text.lower()]
    if len(found_verbs) >= 3:
        strengths.append("Good use of action verbs")
    else:
        weaknesses.append("Use more action verbs (developed, implemented, led, etc.)")

    total_checks = len(strengths) + len(weaknesses)
    strength_score = int((len(strengths) / total_checks) * 100) if total_checks > 0 else 0

    return {
        "strengths": strengths,
        "weaknesses": weaknesses,
        "score": strength_score,
        "word_count": word_count
    }


def categorize_skills(detected_skills):
    """Group detected skills by category."""
    categorized = {}
    for category, category_skills in skill_categories.items():
        matched = [s for s in detected_skills if s.lower() in [cs.lower() for cs in category_skills]]
        if matched:
            categorized[category] = matched
    return categorized


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("resume")
    job_description = request.form.get("job_description", "").strip()

    if not file or file.filename == "":
        return render_template("index.html", error="Please select a file to upload.")

    if not file.filename.endswith((".pdf", ".docx")):
        return render_template("index.html", error="Only PDF and DOCX files are supported.")

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        if file.filename.endswith(".pdf"):
            text = extract_text_from_pdf(filepath)
        else:
            text = extract_text_from_docx(filepath)
    except Exception as e:
        return render_template("index.html", error=f"Error reading file: {str(e)}")

    # Detect skills
    detected_skills = []
    for skill in skills_list:
        if skill.lower() in text.lower():
            detected_skills.append(skill)

    # Remove duplicates
    detected_skills = list(set(detected_skills))

    # ML: Named Entity Recognition
    extracted_entities = {"PERSON": [], "ORG": []}
    if nlp:
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ in ["PERSON", "ORG"]:
                extracted_entities[ent.label_].append(ent.text)
        
        # Clean up dupes and lowercase exacts
        extracted_entities["PERSON"] = list(set([p.strip() for p in extracted_entities["PERSON"] if len(p) > 2]))[:2] # usually only a couple of names
        extracted_entities["ORG"] = list(set([o.strip() for o in extracted_entities["ORG"] if len(o) > 2]))[:10]
        
    # ATS Score calculation (Semantic Match if JD provided, else fallback)
    missing_skills = []
    matched = []
    
    if job_description:
        # Semantic ML Match
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform([job_description, text])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        ats_score = int(similarity * 100)
        
        # Still give them some keyword feedback
        required_skills = ["python", "sql", "machine learning", "docker", "cloud", "aws", "data"]
        matched = list(set(required_skills) & set([s.lower() for s in detected_skills]))
        missing_skills = list(set(required_skills) - set([s.lower() for s in detected_skills]))
    else:
        # Basic Match
        required_skills = ["python", "sql", "machine learning", "docker"]
        matched = list(set(required_skills) & set([s.lower() for s in detected_skills]))
        ats_score = int((len(matched) / len(required_skills)) * 100) if required_skills else 0
        missing_skills = list(set(required_skills) - set([s.lower() for s in detected_skills]))

    # Enhanced features using ML Predictors
    role = predict_role(text)
    top_roles = predict_roles(text)
    categorized_skills = categorize_skills(detected_skills)
    contact_info = extract_contact_info(text)
    resume_strength = calculate_resume_strength(text, detected_skills, contact_info)

    # Clean up uploaded file
    try:
        os.remove(filepath)
    except OSError:
        pass

    return render_template(
        "result.html",
        skills=detected_skills,
        role=role,
        top_roles=top_roles,
        ats_score=ats_score,
        missing_skills=missing_skills,
        matched_count=len(matched),
        missing_count=len(missing_skills),
        categorized_skills=categorized_skills,
        contact_info=contact_info,
        resume_strength=resume_strength,
        filename=file.filename,
        extracted_entities=extracted_entities,
        has_jd=bool(job_description)
    )


if __name__ == "__main__":
    app.run(debug=True)