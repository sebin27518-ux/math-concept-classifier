
import pandas as pd
from pathlib import Path

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"
INPUT = BASE / "output" / "math_all_categorized_deduplicated.csv"

OUTPUT = BASE / "output" / "math_modeling_dataset.csv"
EXCLUDED = BASE / "output" / "excluded_missing_question.csv"

df = pd.read_csv(INPUT, encoding="utf-8-sig")

# question_text가 비어 있거나 공백뿐인 데이터 확인
missing_mask = (
    df["question_text"].isna()
    | df["question_text"].astype(str).str.strip().eq("")
)

# 제외 데이터 별도 저장
excluded = df[missing_mask].copy()

# 모델 학습에 사용할 데이터
modeling = df[~missing_mask].copy()

# 파일 저장
modeling.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
excluded.to_csv(EXCLUDED, index=False, encoding="utf-8-sig")

print("===== 모델 학습용 데이터 생성 결과 =====")
print("기존 데이터:", len(df))
print("입력 텍스트 누락:", len(excluded))
print("학습 가능 데이터:", len(modeling))

print("\n===== 학습/검증 분할 =====")
print(modeling["split"].value_counts())

print("\n===== 분류 영역별 데이터 =====")
print(pd.crosstab(modeling["category"], modeling["split"]))

print("\n===== 제외된 데이터 =====")
if len(excluded) > 0:
    print(
        excluded[
            ["source_data_name", "category", "label_2022"]
        ].to_string(index=False)
    )

print("\n저장 완료:")
print(OUTPUT)
print(EXCLUDED)
