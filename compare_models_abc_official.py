
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# 1. 경로 설정
# ==========================================

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"

DATA_PATH = OUTPUT / "math_concept_official_3way.csv"

METRICS_PATH = OUTPUT / "abc_model_comparison_official.csv"
PREDICTIONS_PATH = OUTPUT / "abc_validation_predictions_official.csv"

# ==========================================
# 2. 데이터 불러오기
# ==========================================

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

train_df = df[df["split"] == "Training"].copy()
valid_df = df[df["split"] == "Validation"].copy()

X_train = train_df["question_text"].fillna("").astype(str)
y_train = train_df["label_2022"].astype(str)

X_valid = valid_df["question_text"].fillna("").astype(str)
y_valid = valid_df["label_2022"].astype(str)

train_classes = set(y_train.unique())
valid_classes = set(y_valid.unique())

missing_valid_classes = train_classes - valid_classes

print("===== 데이터 확인 =====")
print(f"Training: {len(train_df):,}")
print(f"Validation: {len(valid_df):,}")
print(f"전체 클래스: {len(train_classes)}")
print(f"Validation 포함 클래스: {len(valid_classes)}")
print(f"Validation 미포함 클래스: {len(missing_valid_classes)}")

if len(train_classes) != 99:
    raise ValueError("Training 클래스가 99개가 아닙니다.")

if len(valid_classes) != 57:
    raise ValueError("Validation 클래스가 57개가 아닙니다.")

# ==========================================
# 3. Word TF-IDF
# ==========================================

print("\n===== Word TF-IDF 구축 =====")

word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=2,
    max_features=50000,
    sublinear_tf=True
)

X_train_word = word_vectorizer.fit_transform(X_train)
X_valid_word = word_vectorizer.transform(X_valid)

print(f"Word 특징 수: {X_train_word.shape[1]:,}")

# ==========================================
# 4. Character TF-IDF
# ==========================================

print("\n===== Character TF-IDF 구축 =====")

char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    min_df=2,
    max_features=50000,
    sublinear_tf=True
)

X_train_char = char_vectorizer.fit_transform(X_train)
X_valid_char = char_vectorizer.transform(X_valid)

print(f"Character 특징 수: {X_train_char.shape[1]:,}")

X_train_combined = hstack(
    [X_train_word, X_train_char]
).tocsr()

X_valid_combined = hstack(
    [X_valid_word, X_valid_char]
).tocsr()

# ==========================================
# 5. 모델 학습 및 평가
# ==========================================

models = [
    (
        "A_Naive_Bayes",
        MultinomialNB(alpha=0.5),
        X_train_word,
        X_valid_word
    ),
    (
        "B_Word_TFIDF_LinearSVC",
        LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=42
        ),
        X_train_word,
        X_valid_word
    ),
    (
        "C_Word_Char_TFIDF_LinearSVC",
        LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=42
        ),
        X_train_combined,
        X_valid_combined
    )
]

results = []

prediction_data = pd.DataFrame({
    "true_label": y_valid.reset_index(drop=True)
})

for name, model, train_features, valid_features in models:

    print("\n" + "=" * 55)
    print(f"{name} 학습 시작")
    print("=" * 55)

    model.fit(train_features, y_train)

    predictions = model.predict(valid_features)

    accuracy = accuracy_score(y_valid, predictions)

    # Validation에 실제 존재하는 57개 클래스 기준 Macro-F1
    macro_f1 = f1_score(
        y_valid,
        predictions,
        labels=sorted(valid_classes),
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_valid,
        predictions,
        average="weighted",
        zero_division=0
    )

    print(f"Accuracy:    {accuracy:.6f}")
    print(f"Macro-F1:    {macro_f1:.6f}")
    print(f"Weighted-F1: {weighted_f1:.6f}")

    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1_57_classes": macro_f1,
        "weighted_f1": weighted_f1,
        "training_size": len(train_df),
        "validation_size": len(valid_df),
        "training_class_count": len(train_classes),
        "validation_class_count": len(valid_classes)
    })

    prediction_data[name] = predictions

# ==========================================
# 6. 결과 저장
# ==========================================

metrics_df = pd.DataFrame(results)

metrics_df.to_csv(
    METRICS_PATH,
    index=False,
    encoding="utf-8-sig"
)

prediction_data.to_csv(
    PREDICTIONS_PATH,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 7. 최종 비교 출력
# ==========================================

print("\n" + "=" * 70)
print("A/B/C 모델 성능 비교")
print("=" * 70)

print(
    metrics_df[
        [
            "model",
            "accuracy",
            "macro_f1_57_classes",
            "weighted_f1"
        ]
    ].to_string(index=False)
)

print("\n===== 저장 완료 =====")
print(METRICS_PATH)
print(PREDICTIONS_PATH)
