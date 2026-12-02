
import pandas as pd
from pathlib import Path

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"
INPUT = BASE / "output" / "math_grouped_dataset.csv"
OUTPUT = BASE / "output" / "concept_label_distribution.csv"

df = pd.read_csv(INPUT, encoding="utf-8-sig")

# 단일 라벨 데이터만 추출
single_df = df[
    (df["label_count"] == 1) &
    (df["label_2022"].notna())
].copy()

# 성취기준별 데이터 수 계산
distribution = (
    single_df.groupby("label_2022")
    .agg(
        total_count=("label_2022", "size"),
        training_count=("split", lambda x: (x == "Training").sum()),
        validation_count=("split", lambda x: (x == "Validation").sum())
    )
    .reset_index()
    .sort_values("total_count", ascending=False)
)

# 결과 저장
distribution.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("=" * 60)
print("1. 단일 라벨 데이터 현황")
print("=" * 60)

print("전체 데이터:", len(df))
print("단일 라벨 데이터:", len(single_df))
print("복수 라벨 데이터:", len(df[df["label_count"] > 1]))
print("고유 성취기준 수:", len(distribution))

print("\n" + "=" * 60)
print("2. 데이터가 많은 성취기준 TOP 20")
print("=" * 60)

print(distribution.head(20).to_string(index=False))

print("\n" + "=" * 60)
print("3. 데이터가 적은 성취기준 TOP 20")
print("=" * 60)

print(
    distribution.tail(20)
    .sort_values("total_count")
    .to_string(index=False)
)

print("\n" + "=" * 60)
print("4. 데이터 부족 현황")
print("=" * 60)

for threshold in [5, 10, 20, 50]:
    count = (distribution["total_count"] < threshold).sum()
    print(f"{threshold}개 미만인 라벨:", count)

print("\n" + "=" * 60)
print("5. 복수 라벨 데이터 예시")
print("=" * 60)

multi_df = df[df["label_count"] > 1]

cols = [
    col for col in ["question_text", "label_2022", "label_count"]
    if col in df.columns
]

print(multi_df[cols].head(10).to_string(index=False))

print("\n분석 완료!")
print("저장 위치:", OUTPUT)
