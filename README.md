# SentWell-Hinglish

**SentWell-Hinglish** is a beginner-friendly Python and Streamlit chatbot project built for a second-year **Data Science Mini Project (DSMP)**. It analyzes Hinglish (Hindi + English) student conversation text, predicts one of eight wellbeing-related emotions using a local **TF-IDF + Logistic Regression** baseline model, displays a simple supportive response, and visualizes dataset statistics using **Matplotlib**.

> **Academic Disclaimer:** This project is strictly an academic data science demonstration. It is **not** a medical, clinical, or psychological diagnosis tool.

---

## Project Objectives

- Accept Hinglish sentences from a student/user (e.g., *"Mujhe exams ke wajah se bahut stress ho raha hai."*).
- Predict the expressed emotion across 8 core categories:
  `Anxiety`, `Frustration`, `Sadness`, `Happiness`, `Motivation`, `Confusion`, `Sarcasm`, and `Reassurance`.
- Provide a respectful, non-judgmental supportive response.
- Run **100% locally and offline** using free, open-source Python libraries (no paid APIs or external hosted LLMs).

---

## Tech Stack

- **Python**
- **Pandas & OpenPyXL** (handling Excel and CSV datasets)
- **Scikit-learn** (`TfidfVectorizer` + `LogisticRegression`)
- **Streamlit** (web interface)
- **Matplotlib** (dataset analytics charts)

---

## Project Structure

```text
SentWell-Hinglish/
│
├── app.py                  # Streamlit web app (chatbot + Matplotlib analytics)
├── data_cleaning.py        # Step 3: cleans & merges the 7 Excel files into master_dataset.csv
├── prepare_labels.py       # Step 4: normalizes raw annotations & computes agreement
├── train_model.py          # Step 5: trains TF-IDF + Logistic Regression & saves .pkl files
├── chatbot.py              # Step 6: loads .pkl files, predicts emotion, returns response
├── master_dataset.csv      # Cleaned dataset (239 unique Post_ID rows)
├── emotion_model.pkl       # Saved Logistic Regression classifier
├── vectorizer.pkl          # Saved TF-IDF vectorizer
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation & run instructions
├── .gitignore              # Excludes .venv and Python cache files from Git
│
└── data/
    └── original_excel_files/   # Original 7 Excel annotation sheets
```

---

## Dataset Summary & Limitations

- **Source Files:** 7 Excel files covering 4 distinct batches (`239` unique `Post_ID`s total after verifying and removing `Data Annotation Sheet DSMP (1).xlsx` as an exact earlier subset of `Data Annotation Sheet DSMP Ashwini (3).xlsx`, and merging dual-annotated files on `post_id`).
- **Annotator Preservation:** Every annotator's raw label is preserved in its own column (`Annotator_Ashwini`, `Annotator_Vrunda`, `Annotator_Prajwal`, `Annotator_Janhavi`, `Annotator_BatchC_1`, `Annotator_BatchC_2`).
- **Duplicate Text Handling:** 24 rows (12 repeated phrases in Batch B) are flagged via `Duplicate_Text_Flag = True` and deduplicated before train/test splitting to prevent data leakage.
- **Honest Missing Data:** `Wellbeing_Theme`, `Subreddit`, and `Content_Type` exist only for the 59 Reddit rows and are marked `"Not Available"` for the remaining 180 rows rather than fabricated.
- **Label Normalization & Agreement:** Across 239 rows (`0` unmapped):
  - `Agree`: 141 | `Disagree`: 87 | `Partial (One Neutral)`: 11
  - Core class counts: `Anxiety` (53), `Frustration` (46), `Sadness` (28), `Happiness` (26), `Motivation` (23), `Confusion` (21), `Sarcasm` (20), `Reassurance` (18), plus `Neutral / Other` (4).
- **Baseline Model Performance:** Trained on `223` unique Hinglish texts across the 8 core emotions (`178` train / `45` test, stratified 80/20 split), achieving an honest **26.67% test accuracy** (compared to 12.5% random guessing across 8 classes). Modest accuracy is expected because of the small dataset size, Hinglish spelling variations, sarcasm ambiguity, and inter-annotator disagreement. If an input has zero words in the TF-IDF vocabulary, `chatbot.py` falls back to a simple Hinglish keyword baseline.

---

## Installation & How to Run Locally

Open PowerShell inside the `SentWell-Hinglish` folder (or run from its parent folder adjusting paths):

### 1. Create and activate a virtual environment (one-time setup)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install required libraries
```powershell
python -m pip install -r requirements.txt
```

### 3. Run the data & training pipeline (optional — `master_dataset.csv` and `.pkl` files are already included)
```powershell
python data_cleaning.py
python prepare_labels.py
python train_model.py
```

### 4. Test the chatbot in the terminal (optional)
```powershell
python chatbot.py
```

### 5. Launch the Streamlit web app
```powershell
python -m streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

---

## External Evaluation (Viva) Quick Talking Points

1. **Why didn't we concatenate all 7 Excel files directly?**
   The files had different column names, header typos (`annoted_emmotion`), a duplicate subset file (`DSMP (1).xlsx`), and dual-annotated files sharing the same `post_id`s. Merging by `post_id` avoided inflating 239 posts into 417 rows.
2. **Why did we keep English stopwords instead of removing them?**
   In Hinglish, short words like `nahi`, `mat`, `kya`, and `hai` carry critical negation or question meaning (`panic mat kar` vs `panic kar`).
3. **Why is baseline accuracy 26.67%?**
   With 8 classes (`15–52` unique examples per class), informal Hinglish spellings, and `87/239` annotator disagreements, a linear TF-IDF + Logistic Regression model cannot memorize rare words or detect nuanced sarcasm without a larger, more standardized dataset.
4. **How do we prevent data leakage?**
   Repeated phrases (`Duplicate_Text_Flag`) were removed before `train_test_split`, and `stratify=y` kept class proportions balanced across train and test sets.
