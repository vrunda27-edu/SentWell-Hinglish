"""
app.py
------
Steps 7 & 8 of SentWell-Hinglish:
Streamlit web interface featuring:
1. Hinglish Emotion Chatbot (TF-IDF + Logistic Regression with keyword fallback)
2. Dataset Analytics Section (summary metrics + Matplotlib charts)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from chatbot import analyze_hinglish_text, load_model_and_vectorizer


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "master_dataset.csv"

st.set_page_config(
    page_title="SentWell-Hinglish",
    page_icon="💬",
    layout="centered",
)


@st.cache_resource
def get_cached_model():
    """Load the saved ML model and vectorizer once and cache them in memory."""
    return load_model_and_vectorizer()


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the cleaned master_dataset.csv for the analytics section."""
    return pd.read_csv(DATASET_PATH, keep_default_na=False)


def group_wellbeing_theme(theme: str) -> str:
    """
    Group the 59 fine-grained Reddit wellbeing_theme strings into 5 broader
    themes so the Matplotlib bar chart is clear and readable.
    """
    t = str(theme).strip().lower()
    if not t or t == "not available":
        return "Not Available"

    if any(k in t for k in ("exam", "study", "academic", "grades", "engineering", "research", "learning", "coding", "procrastination", "entrance")):
        return "Academic & Study Pressure"
    if any(k in t for k in ("career", "future", "meaning", "life uncertainty", "turning eighteen")):
        return "Career & Future Uncertainty"
    if any(k in t for k in ("overwhelm", "rumination", "anxiety", "stress", "burnout", "comparison", "low motivation")):
        return "Stress, Anxiety & Overthinking"
    if any(k in t for k in ("sleep", "habit", "routine", "discipline", "starting small", "movement", "exercise", "gaming", "balanced", "mindfulness", "breathing", "grounding", "journaling", "thought", "motivation")):
        return "Habits, Sleep & Coping"
    return "Social, Family & Support"


def plot_emotion_distribution(df: pd.DataFrame):
    """Create a Matplotlib bar chart of the emotion counts in master_dataset.csv."""
    counts = df["Emotion"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(counts.index, counts.values, color="#4C78A8", edgecolor="black", alpha=0.9)
    ax.set_title("Emotion Distribution in SentWell-Hinglish Dataset", fontsize=12, fontweight="bold")
    ax.set_xlabel("Emotion Category")
    ax.set_ylabel("Number of Conversations")
    plt.xticks(rotation=30, ha="right")

    # Add exact count labels on top of each bar
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.8,
            str(int(height)),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylim(0, max(counts.values) + 8)
    fig.tight_layout()
    return fig


def plot_wellbeing_themes(df: pd.DataFrame):
    """Create a Matplotlib horizontal bar chart for available wellbeing themes."""
    available_df = df[df["Wellbeing_Theme"] != "Not Available"].copy()
    available_df["Theme_Group"] = available_df["Wellbeing_Theme"].apply(group_wellbeing_theme)
    counts = available_df["Theme_Group"].value_counts().sort_values()

    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh(counts.index, counts.values, color="#54A24B", edgecolor="black", alpha=0.9)
    ax.set_title(
        f"Student Wellbeing Themes (Available for {len(available_df)} Reddit Rows)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Number of Conversations")
    ax.set_ylabel("Wellbeing Category")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.3,
            bar.get_y() + bar.get_height() / 2,
            str(int(width)),
            va="center",
            ha="left",
            fontsize=9,
        )

    ax.set_xlim(0, max(counts.values) + 4)
    fig.tight_layout()
    return fig


def render_chatbot_section() -> None:
    """Render the interactive Hinglish emotion prediction chatbot UI."""
    st.header("Try the Emotion Chatbot")

    user_input = st.text_area(
        "Enter a Hinglish sentence:",
        placeholder="Example: Mujhe exams ke wajah se bahut stress ho raha hai.",
        height=100,
    )

    st.caption(
        "Sample sentences you can try: "
        "`Mujhe exams ke wajah se bahut stress ho raha hai.` | "
        "`Yaar syllabus khatam hi nahi ho raha, dimaag kharab ho gaya.` | "
        "`Koi baat nahi bhai, dheere dheere sab ho jayega.`"
    )

    if st.button("Predict Emotion", type="primary"):
        if not user_input.strip():
            st.warning("Please type a Hinglish sentence before clicking Predict.")
        else:
            model, vectorizer = get_cached_model()
            result = analyze_hinglish_text(user_input, model, vectorizer)

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Predicted Emotion", result["emotion"])
            with col2:
                conf_text = (
                    f"{result['confidence']:.1%}"
                    if result["confidence"] > 0
                    else "Keyword Fallback"
                )
                st.metric("Model Confidence", conf_text)

            st.caption(f"Prediction method: {result['method']}")

            st.markdown("**Chatbot Response:**")
            st.success(result["response"])


def render_analytics_section(df: pd.DataFrame) -> None:
    """Render dataset summary statistics and Matplotlib charts."""
    st.markdown("---")
    st.header("Dataset Analytics")

    total_conversations = len(df)
    total_annotations = int(df["Annotator_Count"].astype(int).sum())
    unique_emotion_classes = df["Emotion"].nunique()
    top_emotions = df["Emotion"].value_counts().head(3)
    top_summary = ", ".join(f"{emo} ({cnt})" for emo, cnt in top_emotions.items())

    m1, m2, m3 = st.columns(3)
    m1.metric("Conversations", total_conversations)
    m2.metric("Individual Labels", total_annotations)
    m3.metric("Emotion Categories", unique_emotion_classes)

    st.write(f"**Most Common Emotions:** {top_summary}")

    # Emotion distribution bar chart
    emotion_fig = plot_emotion_distribution(df)
    st.pyplot(emotion_fig)
    plt.close(emotion_fig)

    # Wellbeing theme distribution chart (for the 59 Reddit rows where available)
    theme_count = int((df["Wellbeing_Theme"] != "Not Available").sum())
    if theme_count > 0:
        theme_fig = plot_wellbeing_themes(df)
        st.pyplot(theme_fig)
        plt.close(theme_fig)
        st.caption(
            f"Note: Wellbeing themes are available for {theme_count} of {total_conversations} "
            "conversations (from the Reddit batch) and grouped from 59 specific sub-themes."
        )

    # Inter-annotator agreement summary
    with st.expander("View Inter-Annotator Agreement & Sample Dataset Rows"):
        st.write("**Inter-Annotator Agreement (Normalized Emotions):**")
        st.dataframe(df["Annotator_Agreement"].value_counts().rename("Count"))
        st.write("**Cleaned Dataset Preview (First 10 Rows):**")
        st.dataframe(
            df[["Post_ID", "Text", "Emotion", "Wellbeing_Theme", "Annotator_Agreement"]].head(10)
        )


def main() -> None:
    """Main entry point for the SentWell-Hinglish Streamlit app."""
    st.title("SentWell-Hinglish")
    st.subheader("Hinglish Student Emotion & Wellbeing Chatbot (DSMP)")

    st.write(
        "Type a Hinglish sentence below to analyze the expressed emotion using "
        "a local **TF-IDF + Logistic Regression** baseline model and receive a "
        "simple supportive response."
    )

    st.info(
        "**Academic Disclaimer:** This chatbot is an academic Data Science Mini Project "
        "demonstration. It does **not** provide medical or psychological diagnosis."
    )

    st.markdown("---")
    render_chatbot_section()

    df = load_dataset()
    render_analytics_section(df)


if __name__ == "__main__":
    main()
