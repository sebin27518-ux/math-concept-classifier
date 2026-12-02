
import pandas as pd
from pathlib import Path

# ==========================================
# 1. 경로 설정
# ==========================================

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"

PREDICTION_PATH = OUTPUT / "final_test_predictions_official.csv"
REPORT_PATH = OUTPUT / "final_classification_report_official.csv"


# ==========================================
# 2. Test 예측 결과 불러오기
# ==========================================

print("===== Test 예측 결과 불러오기 =====")

df = pd.read_csv(
    PREDICTION_PATH,
    encoding="utf-8-sig"
)

errors = df[df["correct"] == False].copy()

print(f"전체 Test 데이터: {len(df):,}개")
print(f"정답 데이터: {len(df) - len(errors):,}개")
print(f"오답 데이터: {len(errors):,}개")
print(f"오답 비율: {len(errors) / len(df) * 100:.2f}%")


# ==========================================
# 3. 성취기준별 오답 분석
# ==========================================

print("\n===== 성취기준별 오답 분석 =====")

class_analysis = (
    df.groupby("label_2022")
    .agg(
        total=("correct", "count"),
        correct=("correct", "sum")
    )
    .reset_index()
)

class_analysis["errors"] = (
    class_analysis["total"] - class_analysis["correct"]
)

class_analysis["accuracy"] = (
    class_analysis["correct"] / class_analysis["total"]
)

class_analysis["error_rate"] = (
    class_analysis["errors"] / class_analysis["total"]
)

class_analysis = class_analysis.sort_values(
    "error_rate",
    ascending=False
)

class_analysis.to_csv(
    OUTPUT / "test_class_error_analysis_official.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n오답률이 높은 성취기준 TOP 15")

print(
    class_analysis[
        ["label_2022", "total", "errors", "accuracy", "error_rate"]
    ].head(15).to_string(index=False)
)


# ==========================================
# 4. 성취기준 혼동 분석
# ==========================================

print("\n===== 성취기준 혼동 분석 =====")

confusion_pairs = (
    errors.groupby(
        ["label_2022", "predicted_label"]
    )
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

confusion_pairs.to_csv(
    OUTPUT / "test_confusion_pairs_official.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n가장 많이 혼동한 성취기준 조합 TOP 15")

print(confusion_pairs.head(15).to_string(index=False))


# ==========================================
# 5. 오답 사례 저장
# ==========================================

print("\n===== 오답 사례 저장 =====")

errors.to_csv(
    OUTPUT / "test_error_examples_official.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 6. 성취기준별 F1-score 분석
# ==========================================

print("\n===== 성취기준별 F1-score 하위 15개 =====")

report = pd.read_csv(
    REPORT_PATH,
    encoding="utf-8-sig",
    index_col=0
)

report.index = report.index.astype(str)

class_rows = report[
    ~report.index.isin(
        ["accuracy", "macro avg", "weighted avg"]
    )
].copy()

if "f1-score" in class_rows.columns:

    for column in ["precision", "recall", "f1-score", "support"]:
        class_rows[column] = pd.to_numeric(
            class_rows[column],
            errors="coerce"
        )

    print(
        class_rows[
            ["precision", "recall", "f1-score", "support"]
        ]
        .sort_values("f1-score")
        .head(15)
        .to_string()
    )


# ==========================================
# 7. 최종 완료
# ==========================================

print("\n================================")
print("공식 Test 오답 분석 완료")
print("================================")

print("생성 파일:")
print("1. test_class_error_analysis_official.csv")
print("2. test_confusion_pairs_official.csv")
print("3. test_error_examples_official.csv")

print("================================")
