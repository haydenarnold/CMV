# claim_premise_cv.py  (metrics‑saving version)
import os, json, random, time
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report, accuracy_score
from dotenv import load_dotenv
from openai import OpenAI

# -----------------------------  CONFIG
CSV_PATH        = "claims_and_premises.csv"
K               = 5                         # k‑folds
EX_PER_CLASS    = 3                         # few‑shot examples per label
MODEL_NAME      = "gpt-4o-mini"
TEMP            = 0.0
SLEEP_SECONDS   = 0.15

# -----------------------------  DATA
df = pd.read_csv(CSV_PATH)
df["type"] = df["type"].str.lower()

# -----------------------------  HELPERS
def build_few_shot(train_df, n=EX_PER_CLASS):
    blocks = []
    for label in ("claim", "premise"):
        subset = train_df[train_df["type"] == label]
        for _, row in subset.sample(n=min(n, len(subset)), random_state=42).iterrows():
            blocks.append(f"[Example]\nArgument: \"{row['text']}\"\nType: {label.capitalize()}\n")
    random.shuffle(blocks)
    return "\n".join(blocks)

SYSTEM_DEF = (
    "You are a meticulous argument analyst.  "
    "Label the given argument with exactly one of:\n"
    "- Claim   : a statement expressing a stance or judgment.\n"
    "- Premise : evidence or reasoning supporting a claim.\n\n"
    "Answer ONLY with the label text."
)
def make_msgs(arg, fewshot):
    user = f"{SYSTEM_DEF}\n\n# Few‑shot examples\n{fewshot}\n# New argument\nArgument: \"{arg}\"\nType:"
    return [{"role": "user", "content": user}]

# -----------------------------  CLIENT
client = OpenAI(api_key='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')

# -----------------------------  CV LOOP
kf            = KFold(n_splits=K, shuffle=True, random_state=42)
all_preds     = []
fold_metrics  = []

for fold, (tr_idx, va_idx) in enumerate(kf.split(df), start=1):
    train_df, val_df = df.iloc[tr_idx], df.iloc[va_idx]
    fewshot          = build_few_shot(train_df)

    y_true, y_pred = [], []
    for i, row in val_df.iterrows():
        msgs = make_msgs(row["text"], fewshot)
        try:
            resp  = client.chat.completions.create(model=MODEL_NAME, messages=msgs, temperature=TEMP)
            label = resp.choices[0].message.content.strip().lower()
        except Exception as e:
            print(f"[Fold {fold}] error row {i}: {e}")
            label = "error"
        y_true.append(row["type"])
        y_pred.append(label)
        all_preds.append({"fold": fold, "text": row["text"], "true": row["type"], "pred": label})
        time.sleep(SLEEP_SECONDS)

    # metrics for this fold
    report = classification_report(
        y_true, y_pred, labels=["claim", "premise"], zero_division=0, output_dict=True
    )
    acc    = accuracy_score(y_true, y_pred)
    fold_metrics.append({
        "fold": fold,
        "precision": report["macro avg"]["precision"],
        "recall":    report["macro avg"]["recall"],
        "f1":        report["macro avg"]["f1-score"],
        "accuracy":  acc,
    })

    print(f"\n=== Fold {fold} ===")
    print(classification_report(y_true, y_pred, labels=["claim", "premise"], zero_division=0))

# -----------------------------  AGGREGATE
metrics_df = pd.DataFrame(fold_metrics)
macro_avg  = metrics_df.mean(numeric_only=True).to_dict()

print("\n==========  k‑Fold Macro Averages ==========")
for k, v in macro_avg.items():
    print(f"{k.capitalize():9}: {v:.3f}")

# -----------------------------  SAVE OUTPUTS
pd.DataFrame(all_preds).to_csv("claim_premise_cv_predictions.csv", index=False)
metrics_df.to_csv("claim_premise_cv_fold_metrics.csv", index=False)

with open("claim_premise_cv_macro_avg.json", "w", encoding="utf-8") as f:
    json.dump(macro_avg, f, indent=2)

print("\nSaved:")
print(" • claim_premise_cv_predictions.csv  (per‑argument predictions)")
print(" • claim_premise_cv_fold_metrics.csv (per‑fold metrics)")
print(" • claim_premise_cv_macro_avg.json   (macro averages)")
