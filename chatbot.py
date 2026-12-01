"""
chatbot.py
----------
Step 6 of SentWell-Hinglish:
Loads the trained TF-IDF vectorizer and Logistic Regression model, predicts
the emotion for a user's Hinglish sentence, and returns a simple, respectful
supportive response.

Includes a simple keyword-based baseline fallback only when the input text
contains zero words recognized by the TF-IDF vocabulary.
Note: Academic demonstration only — not a medical or psychological tool.
"""

from pathlib import Path
import pickle

from train_model import preprocess_hinglish_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "emotion_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

# Respectful, non-judgmental responses for each of the 8 core emotions
EMOTION_RESPONSES: dict[str, str] = {
    "Anxiety": (
        "It sounds like you may be feeling anxious. Try taking a short break "
        "and approaching one task at a time."
    ),
    "Frustration": (
        "It seems that something is frustrating you. Taking a moment to pause may help."
    ),
    "Motivation": (
        "That's a positive mindset! Keep taking small steps towards your goal."
    ),
    "Sadness": (
        "It sounds like you may be feeling low. Consider talking to someone you trust."
    ),
    "Sarcasm": (
        "Your sentence may contain sarcasm. The meaning might depend on the context."
    ),
    "Happiness": (
        "It sounds like you're feeling positive or relieved! Keep enjoying the good moments."
    ),
    "Confusion": (
        "It seems things feel unclear right now. Breaking the problem into smaller "
        "questions or asking a peer may help."
    ),
    "Reassurance": (
        "That sounds calm and reassuring. Supportive words can make stressful situations "
        "feel a little lighter."
    ),
}

# Simple Hinglish keyword baseline used only if TF-IDF sees 0 known words
KEYWORD_BASELINE: dict[str, tuple[str, ...]] = {
    "Anxiety": ("stress", "tension", "panic", "dar", "darr", "scared", "overthink", "worry", "exam", "backlog"),
    "Frustration": ("frustrat", "bakwas", "dimag", "dimaag", "irritat", "angry", "gussa", "thak", "burnout", "pareshan"),
    "Sadness": ("sad", "udaas", "akela", "lonely", "cry", "rona", "rote", "disappoint", "hurt", "fail"),
    "Motivation": ("try", "karunga", "karungi", "focus", "goal", "mehnat", "utho", "hope", "confident", "fight"),
    "Happiness": ("happy", "khush", "mast", "mazaa", "maza", "relief", "shukar", "great", "badhiya", "chill"),
    "Confusion": ("samajh", "confus", "kya karu", "kya kare", "kaise", "doubt", "unsure", "pata nahi"),
    "Sarcasm": ("waah", "wah", "lol", "harvard", "fielding", "moh maya", "kya hi"),
    "Reassurance": ("mat kar", "theek", "thik", "beet", "normal", "calm", "sab sahi", "dont worry"),
}


def load_model_and_vectorizer():
    """Load the saved Logistic Regression model and TF-IDF vectorizer from disk."""
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model, vectorizer


def keyword_baseline_predict(clean_text: str) -> str:
    """Simple fallback rule when no words match the trained TF-IDF vocabulary."""
    for emotion, keywords in KEYWORD_BASELINE.items():
        if any(kw in clean_text for kw in keywords):
            return emotion
    return "Confusion"


def get_response_for_emotion(emotion: str) -> str:
    """Return the supportive message mapped to the predicted emotion."""
    return EMOTION_RESPONSES.get(
        emotion,
        "Thank you for sharing. Take things one step at a time.",
    )


def analyze_hinglish_text(user_text: str, model=None, vectorizer=None) -> dict:
    """
    Predict emotion and generate a supportive chatbot response.
    Returns a dictionary with emotion, confidence, method, and response.
    """
    cleaned = preprocess_hinglish_text(user_text)
    if not cleaned:
        return {
            "emotion": "Unknown",
            "confidence": 0.0,
            "method": "None",
            "response": "Please enter a Hinglish sentence so I can analyze it.",
        }

    if model is None or vectorizer is None:
        model, vectorizer = load_model_and_vectorizer()

    # Convert the cleaned sentence into TF-IDF numbers
    text_vec = vectorizer.transform([cleaned])

    # Check if at least one word/phrase was recognized by the TF-IDF vocabulary
    if text_vec.nnz > 0:
        predicted_emotion = str(model.predict(text_vec)[0])
        probabilities = model.predict_proba(text_vec)[0]
        confidence = float(max(probabilities))
        method = "TF-IDF + Logistic Regression"
    else:
        predicted_emotion = keyword_baseline_predict(cleaned)
        confidence = 0.0
        method = "Keyword Baseline Fallback (out-of-vocabulary input)"

    return {
        "emotion": predicted_emotion,
        "confidence": confidence,
        "method": method,
        "response": get_response_for_emotion(predicted_emotion),
    }


if __name__ == "__main__":
    loaded_model, loaded_vectorizer = load_model_and_vectorizer()
    sample_inputs = [
        "Mujhe exams ke wajah se bahut stress ho raha hai.",
        "Yaar syllabus khatam hi nahi ho raha, dimaag kharab ho gaya.",
        "Koi baat nahi bhai, dheere dheere sab ho jayega.",
        "Aaj assignment submit ho gaya, bahut relief lag raha hai!",
        "Haan haan, bina padhe toh top hi kar lunga.",
    ]

    for sentence in sample_inputs:
        result = analyze_hinglish_text(sentence, loaded_model, loaded_vectorizer)
        print("-" * 70)
        print(f"Input:      {sentence}")
        print(f"Emotion:    {result['emotion']} (Confidence: {result['confidence']:.1%})")
        print(f"Method:     {result['method']}")
        print(f"Response:   {result['response']}")
