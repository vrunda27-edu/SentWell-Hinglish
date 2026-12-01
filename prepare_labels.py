"""
prepare_labels.py
-----------------
Step 4 of SentWell-Hinglish:
Reads `master_dataset.csv`, inspects the two raw student emotion annotations
per conversation, maps raw free-form labels (with typos and compound tags)
into consistent core emotions using transparent rules, records inter-annotator
agreement, and updates `master_dataset.csv`.
"""

from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "master_dataset.csv"

# Core target emotions aligned with the SentWell-Hinglish project objective
CORE_EMOTIONS = [
    "Happiness",
    "Sadness",
    "Anxiety",
    "Frustration",
    "Motivation",
    "Confusion",
    "Sarcasm",
    "Reassurance",
]

# Ordered keyword rules: checked in priority order against lowercased raw labels.
# More specific categories (like Sarcasm or Reassurance) appear carefully so
# compound labels such as "Humour / Sarcasm" map to Sarcasm rather than Happiness.
KEYWORD_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "Sarcasm",
        (
            "sarcas",
            "mockery",
            "dark hum",
            "cynicism",
            "contempt",
            "amusement / sarcasm",
            "amusement / shock",
            "humour / frustration",
            "humor / disappointment",
            "humor / indifference",
            "indifference / humor",
            "confidence / humour",
        ),
    ),
    (
        "Reassurance",
        (
            "reassur",
            "comfort",
            "empathy",
            "validation",
            "acceptance",
            "encouragement / support",
            "advice / encouragement",
            "confidence / assurance",
            "confidence ? assurance",
            "openness",
            "agreement",
            "relatability",
        ),
    ),
    (
        "Anxiety",
        (
            "anxi",
            "stress",
            "fear",
            "scare",
            "worry",
            "worried",
            "nervous",
            "overwhelm",
            "overload",
            "overthink",
            "rumination",
            "panic",
            "uneas",
            "pressure",
            "self-doubt",
            "self doubt",
            "insecur",
            "inadequa",
            "apprehens",
            "hesitat",
            "intimidat",
            "startle",
            "dread",
            "distress",
            "vulnerab",
            "caution",
            "warning",
            "concern",
            "anticipatory",
            "anticipation",
            "expectation / dependence",
        ),
    ),
    (
        "Frustration",
        (
            "frustrat",
            "anger",
            "irritat",
            "annoy",
            "burnout",
            "exhaust",
            "impatien",
            "dislike",
            "dissatisf",
            "resent",
            "complaint",
            "reluctan",
            "procastinat",
            "procrastinat",
            "dismiss",
            "condemn",
            "admonish",
            "defiance",
            "rejection",
            "disdain",
            "resign",
            "finality",
            "loathing",
            "injustice",
            "distrust",
            "pain",
            "hardship",
        ),
    ),
    (
        "Sadness",
        (
            "sad",
            "lonel",
            "isolat",
            "withdraw",
            "discomfort",
            "hurt",
            "sensitiv",
            "disappoint",
            "defeat",
            "regret",
            "remorse",
            "guilt",
            "shame",
            "embarrass",
            "apology",
            "self-deprec",
            "self deprec",
            "self degrad",
            "self critic",
            "hopeless",
            "low motivation",
            "lethargy",
            "homesick",
            "pessimis",
            "fatalis",
            "discourage",
            "upset",
        ),
    ),
    (
        "Confusion",
        (
            "confus",
            "uncertain",
            "unsure",
            "curios",
            "curious",
            "lack of direction",
            "helpless",
            "help-seeking",
            "shock",
            "surprise",
            "disbelief",
            "forgetful",
        ),
    ),
    (
        "Motivation",
        (
            "motivat",
            "determin",
            "encourag",
            "hope",
            "confiden",
            "self belief",
            "accomplish",
            "optimis",
            "optimu",
            "preserv",
            "persever",
            "realization",
            "purposeful",
            "rectification",
            "pride",
        ),
    ),
    (
        "Happiness",
        (
            "happ",
            "joy",
            "relief",
            "relieved",
            "calm",
            "contentment",
            "peace",
            "gratitud",
            "thankful",
            "appreciat",
            "satisf",
            "excit",
            "exicit",
            "congrat",
            "restful",
            "self care",
            "balance",
            "positive",
            "ease",
            "enjoy",
            "humor / relief",
            "relief / humour",
            "amused",
        ),
    ),
]

# Explicit neutral/casual tags that do not belong to the 8 core emotion classes
NEUTRAL_KEYWORDS = (
    "neutral",
    "indifferen",
    "casual",
    "causual",
    "mindfulness",
    "clarity",
    "alertness",
    "awreness",
    "awareness",
    "self control",
    "exclusion",
    "appeal",
    "convenience",
)

# Exact overrides for single words/typos that could collide with substring rules
EXACT_OVERRIDES = {
    "degradation": "Frustration",
    "need for solitude": "Neutral / Other",
    "encouagement": "Motivation",
}


def normalize_emotion_label(raw_label: str) -> str:
    """Map a single raw student annotation into a core emotion or 'Neutral / Other'."""
    text = str(raw_label).strip().lower()
    if not text:
        return ""

    if text in EXACT_OVERRIDES:
        return EXACT_OVERRIDES[text]

    # Check specific neutral tags first unless paired with a stronger emotion
    if text in {"neutral", "neutral / calm", "indifferent / causual", "casualness / indifference", "casual / indifferent", "indifference / casualness", "casual planning", "convenience / study strategy", "exclusion", "appeal", "mindfulness", "clarity", "alertness", "awreness", "self control"}:
        return "Neutral / Other"

    for core_emotion, keywords in KEYWORD_RULES:
        if any(kw in text for kw in keywords):
            return core_emotion

    for kw in NEUTRAL_KEYWORDS:
        if kw in text:
            return "Neutral / Other"

    return "Unmapped"


def get_row_annotations(row: pd.Series) -> tuple[str, str]:
    """Return the two non-empty raw emotion labels for a row based on its batch."""
    ordered_cols = [
        "Annotator_Ashwini",
        "Annotator_Vrunda",
        "Annotator_Prajwal",
        "Annotator_Janhavi",
        "Annotator_BatchC_1",
        "Annotator_BatchC_2",
    ]
    labels = [str(row[c]).strip() for c in ordered_cols if str(row[c]).strip() != ""]
    first = labels[0] if len(labels) >= 1 else ""
    second = labels[1] if len(labels) >= 2 else ""
    return first, second


def prepare_emotion_labels() -> pd.DataFrame:
    """Normalize raw annotations into core emotions and save back to master_dataset.csv."""
    df = pd.read_csv(DATASET_PATH, keep_default_na=False)

    raw_1_list, raw_2_list = [], []
    norm_1_list, norm_2_list = [], []
    primary_list, agreement_list = [], []

    for _, row in df.iterrows():
        raw_1, raw_2 = get_row_annotations(row)
        norm_1 = normalize_emotion_label(raw_1)
        norm_2 = normalize_emotion_label(raw_2)

        raw_1_list.append(raw_1)
        raw_2_list.append(raw_2)
        norm_1_list.append(norm_1)
        norm_2_list.append(norm_2)

        if norm_1 == norm_2 and norm_1 != "":
            agreement_list.append("Agree")
            primary_list.append(norm_1)
        elif norm_1 == "Neutral / Other" and norm_2 in CORE_EMOTIONS:
            agreement_list.append("Partial (One Neutral)")
            primary_list.append(norm_2)
        elif norm_2 == "Neutral / Other" and norm_1 in CORE_EMOTIONS:
            agreement_list.append("Partial (One Neutral)")
            primary_list.append(norm_1)
        else:
            agreement_list.append("Disagree")
            primary_list.append(norm_1 if norm_1 else norm_2)

    df["Raw_Label_1"] = raw_1_list
    df["Raw_Label_2"] = raw_2_list
    df["Normalized_Emotion_1"] = norm_1_list
    df["Normalized_Emotion_2"] = norm_2_list
    df["Annotator_Agreement"] = agreement_list
    df["Emotion"] = primary_list

    # Check if any label was left unmapped
    unmapped = df[(df["Normalized_Emotion_1"] == "Unmapped") | (df["Normalized_Emotion_2"] == "Unmapped")]
    print(f"Total rows processed: {len(df)}")
    print(f"Unmapped label rows: {len(unmapped)}")
    if len(unmapped) > 0:
        print(unmapped[["Post_ID", "Raw_Label_1", "Normalized_Emotion_1", "Raw_Label_2", "Normalized_Emotion_2"]])

    print("\nInter-Annotator Agreement on Normalized Core Emotions:")
    print(df["Annotator_Agreement"].value_counts())

    print("\nFinal Target Emotion Distribution:")
    print(df["Emotion"].value_counts())

    df.to_csv(DATASET_PATH, index=False, encoding="utf-8-sig")
    print(f"\nUpdated {DATASET_PATH} with normalized Emotion labels.")
    return df


if __name__ == "__main__":
    prepare_emotion_labels()
