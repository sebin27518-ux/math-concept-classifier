
import pandas as pd
import joblib

from pathlib import Path
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report


BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"

DATA_PATH = OUTPUT / "math_concept_official_3way.csv"


# ==================================================
# 1. 데이터 불러오기
# ==================================================

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

train_df = df[df["split"] == "Training"].copy()
valid_df = df[df["split"] == "Validation"].copy()
test_df = df[df["split"] == "Test"].copy()

print("===== 데이터 확인 =====")
print(f"Training: {len(train_df):,}")
print(f"Validation: {len(valid_df):,}")
print(f"Test: {len(test_df):,}")

X_train = train_df["question_text"].astype(str)
y_train = train_df["label_2022"]

X_valid = valid_df["question_text"].astype(str)
y_valid = valid_df["label_2022"]

X_test = test_df["question_text"].astype(str)
y_test = test_df["label_2022"]

# 최종 분류기 학습 데이터: Training + Validation
train_valid_df = pd.concat(
    [train_df, valid_df],
    ignore_index=True
)

y_train_final = train_valid_df["label_2022"]

all_classes = sorted(train_valid_df["label_2022"].unique())

print(f"최종 분류기 학습 데이터: {len(train_valid_df):,}")
print(f"최종 클래스 수: {len(all_classes)}")
print(f"Test 클래스 수: {test_df['label_2022'].nunique()}")


# ==================================================
# 2. Word TF-IDF
#    반드시 Training 데이터만으로 fit
# ==================================================

print("\n===== Word TF-IDF 구축 =====")

word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=2,
    max_features=50000,
    sublinear_tf=True
)

# Training에서만 어휘 및 IDF 학습
X_train_word = word_vectorizer.fit_transform(X_train)

# Validation과 Test는 기존 Vectorizer로 변환만 수행
X_valid_word = word_vectorizer.transform(X_valid)
X_test_word = word_vectorizer.transform(X_test)

print(f"Word 특징 수: {len(word_vectorizer.vocabulary_):,}")


# ==================================================
# 3. Character TF-IDF
#    반드시 Training 데이터만으로 fit
# ==================================================

print("\n===== Character TF-IDF 구축 =====")

char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    min_df=2,
    max_features=50000,
    sublinear_tf=True
)

# Training에서만 어휘 및 IDF 학습
X_train_char = char_vectorizer.fit_transform(X_train)

# Validation과 Test는 기존 Vectorizer로 변환만 수행
X_valid_char = char_vectorizer.transform(X_valid)
X_test_char = char_vectorizer.transform(X_test)

print(f"Character 특징 수: {len(char_vectorizer.vocabulary_):,}")


# ==================================================
# 4. Word + Character 결합
# ==================================================

X_train_all = hstack(
    [X_train_word, X_train_char]
).tocsr()

X_valid_all = hstack(
    [X_valid_word, X_valid_char]
).tocsr()

X_test_all = hstack(
    [X_test_word, X_test_char]
).tocsr()

# 최종 분류기 학습용 특징:
# Training + Validation
X_train_final = vstack(
    [X_train_all, X_valid_all]
).tocsr()

print(f"\n최종 특징 학습 데이터: {X_train_final.shape}")
print(f"Test 특징 데이터: {X_test_all.shape}")


# ==================================================
# 5. 최종 SVM 학습
# ==================================================

print("\n===== 최종 모델 학습 시작 =====")

model = LinearSVC(
    C=1.0,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_final, y_train_final)

print("모델 학습 완료!")


# ==================================================
# 6. Test 최종 평가
# ==================================================

print("\n===== Test 최종 평가 =====")

predictions = model.predict(X_test_all)

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=all_classes,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=all_classes,
    average="weighted",
    zero_division=0
)

print(f"Accuracy:    {accuracy:.6f}")
print(f"Macro-F1:    {macro_f1:.6f}")
print(f"Weighted-F1: {weighted_f1:.6f}")


# ==================================================
# 7. 클래스별 성능 저장
# ==================================================

report = classification_report(
    y_test,
    predictions,
    labels=all_classes,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    OUTPUT / "final_classification_report_official.csv",
    encoding="utf-8-sig"
)


# ==================================================
# 8. Test 예측 결과 저장
# ==================================================

prediction_df = test_df[
    ["question_text", "label_2022"]
].copy()

prediction_df["predicted_label"] = predictions
prediction_df["correct"] = (
    prediction_df["label_2022"]
    == prediction_df["predicted_label"]
)

prediction_df.to_csv(
    OUTPUT / "final_test_predictions_official.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 9. 모델 및 Vectorizer 저장
# ==================================================

joblib.dump(
    model,
    OUTPUT / "final_word_char_svm_model_official.pkl"
)

joblib.dump(
    word_vectorizer,
    OUTPUT / "final_word_vectorizer_official.pkl"
)

joblib.dump(
    char_vectorizer,
    OUTPUT / "final_char_vectorizer_official.pkl"
)


# ==================================================
# 10. 최종 성능 저장
# ==================================================

metrics = pd.DataFrame([{
    "model": "Word + Character TF-IDF + LinearSVC",
    "C": 1.0,
    "class_weight": "balanced",
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "tfidf_fit_size": len(train_df),
    "classifier_training_size": len(train_valid_df),
    "test_size": len(test_df),
    "class_count": len(all_classes)
}])

metrics.to_csv(
    OUTPUT / "final_model_metrics_official.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 최종 모델 저장 완료 =====")
print(f"저장 위치: {OUTPUT}")
print(f"TF-IDF fit 데이터: {len(train_df):,}")
print(f"분류기 학습 데이터: {len(train_valid_df):,}")
print(f"Test 데이터: {len(test_df):,}")
