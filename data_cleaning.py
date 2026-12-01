"""
data_cleaning.py
----------------
Step 3 of SentWell-Hinglish:
Reads the 7 original Excel files from `data/original_excel_files/`,
handles their different column names and duplicate records safely,
preserves each student annotator's labels separately, and saves
the cleaned combined table to `master_dataset.csv`.
"""

from pathlib import Path
import pandas as pd


# Paths relative to the SentWell-Hinglish project folder
BASE_DIR = Path(__file__).resolve().parent
EXCEL_DIR = BASE_DIR / "data" / "original_excel_files"
OUTPUT_CSV = BASE_DIR / "master_dataset.csv"


def clean_text(value) -> str:
    """Clean a text cell by removing extra spaces and non-breaking spaces."""
    if pd.isna(value):
        return ""
    # Replace non-breaking spaces (\xa0) often copied from browsers/Excel
    text = str(value).replace("\xa0", " ")
    # Collapse multiple spaces/newlines into single spaces
    return " ".join(text.split()).strip()


def load_excel_clean_headers(filename: str, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load an Excel sheet and strip whitespace from all column names."""
    filepath = EXCEL_DIR / filename
    df = pd.read_excel(filepath, sheet_name=sheet_name, dtype=str)
    # Remove accidental leading/trailing spaces in headers (e.g. ' post_id')
    df.columns = [str(col).strip() for col in df.columns]
    # Clean string cells across all columns
    for col in df.columns:
        df[col] = df[col].apply(clean_text)
    return df


def load_batch_a_reddit_ashwini_vrunda() -> pd.DataFrame:
    """
    Batch A (D1_01_*):
    - `Reddit_wellbeing_hinglish_60(2).xlsx` holds full text & wellbeing_theme.
    - `Data Annotation Sheet DSMP Ashwini (3).xlsx` holds Ashwini & Vrunda labels.
    - `Data Annotation Sheet DSMP (1).xlsx` is an earlier single-annotator copy
      of Ashwini's sheet; we verify it and skip duplicating those rows.
    """
    reddit_df = load_excel_clean_headers("Reddit_wellbeing_hinglish_60(2).xlsx")
    ash_vru_df = load_excel_clean_headers("Data Annotation Sheet DSMP Ashwini (3).xlsx")
    old_copy_df = load_excel_clean_headers("Data Annotation Sheet DSMP (1).xlsx")

    # Verify duplicate file before skipping it
    overlap_ids = set(old_copy_df["post_id"]) & set(ash_vru_df["post_id"])
    print(
        f"[Batch A] Verified 'Data Annotation Sheet DSMP (1).xlsx' shares "
        f"{len(overlap_ids)}/{len(old_copy_df)} post_ids with Ashwini (3) -> skipping duplicate file."
    )

    # Fix minor typos in content_type (e.g. 'coomment' -> 'Comment')
    reddit_df["content_type"] = (
        reddit_df["content_type"]
        .str.lower()
        .replace({"coomment": "comment"})
        .str.title()
    )

    # Merge Reddit metadata with Ashwini + Vrunda annotations using post_id
    merged = pd.merge(
        reddit_df,
        ash_vru_df[
            [
                "post_id",
                "emotional_phrase",
                "phrase_translation",
                "annoted_emotion / Ashwini",
                "annoted_emotion / Vrunda",
            ]
        ],
        on="post_id",
        how="inner",
    )

    return pd.DataFrame(
        {
            "Post_ID": merged["post_id"],
            "Source_Batch": "Batch_A_Reddit_Ashwini_Vrunda",
            "Text": merged["raw_text"],
            "Emotional_Phrase": merged["emotional_phrase"],
            "Phrase_Translation": merged["phrase_translation"],
            "Wellbeing_Theme": merged["wellbeing_theme"],
            "Subreddit": merged["subreddit"],
            "Content_Type": merged["content_type"],
            "Annotator_Ashwini": merged["annoted_emotion / Ashwini"],
            "Annotator_Vrunda": merged["annoted_emotion / Vrunda"],
            "Annotator_Prajwal": "",
            "Annotator_Janhavi": "",
            "Annotator_BatchC_1": "",
            "Annotator_BatchC_2": "",
        }
    )


def load_batch_b_prajwal_vrunda() -> pd.DataFrame:
    """Batch B (D1-06-*): Prajwal and Vrunda annotations."""
    df = load_excel_clean_headers("DataAnnotationPrajwal (3).xlsx")

    return pd.DataFrame(
        {
            "Post_ID": df["post_id"],
            "Source_Batch": "Batch_B_Prajwal_Vrunda",
            "Text": df["emotional_phrase"],
            "Emotional_Phrase": df["emotional_phrase"],
            "Phrase_Translation": df["phrase_translation"],
            "Wellbeing_Theme": "Not Available",
            "Subreddit": "Not Available",
            "Content_Type": "Not Available",
            "Annotator_Ashwini": "",
            "Annotator_Vrunda": df["Annotated emotion/ vrunda"],
            "Annotator_Prajwal": df["annotated_emotion/ Prajwal"],
            "Annotator_Janhavi": "",
            "Annotator_BatchC_1": "",
            "Annotator_BatchC_2": "",
        }
    )


def load_batch_c_dsmp_dual() -> pd.DataFrame:
    """
    Batch C (12-D1-*):
    `dsmp annotation (1) (2).xlsx` and `dsmp annotation (2).xlsx` contain
    the exact same 60 Post IDs and Raw Texts labeled by two different annotators.
    We merge them on Post Id so each conversation appears once with both labels.
    """
    df1 = load_excel_clean_headers("dsmp annotation (1) (2).xlsx")
    df2 = load_excel_clean_headers("dsmp annotation (2).xlsx")

    merged = pd.merge(
        df1[["Post Id", "Raw Text", "Phrase Translation", "Annotated Emotion"]],
        df2[["Post Id", "Annoted Emotion"]],
        on="Post Id",
        how="inner",
    )

    return pd.DataFrame(
        {
            "Post_ID": merged["Post Id"],
            "Source_Batch": "Batch_C_DSMP_Dual",
            "Text": merged["Raw Text"],
            "Emotional_Phrase": merged["Raw Text"],
            "Phrase_Translation": merged["Phrase Translation"],
            "Wellbeing_Theme": "Not Available",
            "Subreddit": "Not Available",
            "Content_Type": "Not Available",
            "Annotator_Ashwini": "",
            "Annotator_Vrunda": "",
            "Annotator_Prajwal": "",
            "Annotator_Janhavi": "",
            "Annotator_BatchC_1": merged["Annotated Emotion"],
            "Annotator_BatchC_2": merged["Annoted Emotion"],
        }
    )


def load_batch_d_janhavi_ashwini() -> pd.DataFrame:
    """Batch D (POST_101+): Janhavi and Ashwini annotations."""
    df = load_excel_clean_headers("janhavi.xlsx")

    return pd.DataFrame(
        {
            "Post_ID": df["post_id"],
            "Source_Batch": "Batch_D_Janhavi_Ashwini",
            "Text": df["emotional_phrase"],
            "Emotional_Phrase": df["emotional_phrase"],
            "Phrase_Translation": df["phrase_translation"],
            "Wellbeing_Theme": "Not Available",
            "Subreddit": "Not Available",
            "Content_Type": "Not Available",
            "Annotator_Ashwini": df["annoted_emmotion/Ashwini"],
            "Annotator_Vrunda": "",
            "Annotator_Prajwal": "",
            "Annotator_Janhavi": df["annoted_emotion/Janhavi"],
            "Annotator_BatchC_1": "",
            "Annotator_BatchC_2": "",
        }
    )


def build_master_dataset() -> pd.DataFrame:
    """Combine all 4 batches, compute annotation metadata, and flag duplicate texts."""
    batches = [
        load_batch_a_reddit_ashwini_vrunda(),
        load_batch_b_prajwal_vrunda(),
        load_batch_c_dsmp_dual(),
        load_batch_d_janhavi_ashwini(),
    ]

    master_df = pd.concat(batches, ignore_index=True)

    # Check how many annotators labeled each row
    annotator_cols = [
        "Annotator_Ashwini",
        "Annotator_Vrunda",
        "Annotator_Prajwal",
        "Annotator_Janhavi",
        "Annotator_BatchC_1",
        "Annotator_BatchC_2",
    ]
    master_df["Annotator_Count"] = master_df[annotator_cols].apply(
        lambda row: sum(1 for val in row if str(val).strip() != ""), axis=1
    )
    master_df["Annotation_Status"] = master_df["Annotator_Count"].apply(
        lambda n: "Dual Annotated" if n >= 2 else ("Single Annotated" if n == 1 else "Unannotated")
    )

    # Flag rows where the normalized Text appears more than once (e.g., repeated phrases in Batch B)
    normalized_text = master_df["Text"].str.lower().str.strip()
    master_df["Duplicate_Text_Flag"] = normalized_text.duplicated(keep=False)

    # Remove exact duplicate Post_IDs if any accidentally existed
    before_dedup = len(master_df)
    master_df = master_df.drop_duplicates(subset=["Post_ID"], keep="first").reset_index(drop=True)
    print(f"Combined {before_dedup} rows -> {len(master_df)} unique Post_ID rows.")
    print(f"Rows with repeated Text strings (flagged): {int(master_df['Duplicate_Text_Flag'].sum())}")

    master_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved cleaned dataset to: {OUTPUT_CSV}")
    return master_df


if __name__ == "__main__":
    df = build_master_dataset()
    print("\nDataset Summary:")
    print(df["Source_Batch"].value_counts())
    print("\nAnnotation Status:")
    print(df["Annotation_Status"].value_counts())
