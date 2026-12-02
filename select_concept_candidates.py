
import pandas as pd
from pathlib import Path

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"
INPUT = BASE / "output" / "concept_label_distribution.csv"

OUTPUT = BASE / "output" / "concept_candidates.csv"

df = pd.read_csv(INPUT, encoding="utf-8-sig")

# 1차 후보 선정 기준
candidates = df[
    (df["total_count"] >= 50) &
    (df["training_count"] >= 30) &
    (df["validation_count"] >= 5)
].copy()

# 후보 데이터 정렬
candidates = candidates.sort_values(
    "total_count",
    ascending=False
)

candidates.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 60)
print("1. 세부 개념 분류 후보 선정 결과")
print("=" * 60)

print("전체 성취기준:", len(df))
print("선정된 후보:", len(candidates))
print("제외된 성취기준:", len(df) - len(candidates))

print("\n" + "=" * 60)
print("2. 선정된 개념 목록")
print("=" * 60)

print(candidates.to_string(index=False))

print("\n" + "=" * 60)
print("3. 데이터 수 요약")
print("=" * 60)

if len(candidates) > 0:
    print("최소 데이터 수:", candidates["total_count"].min())
    print("최대 데이터 수:", candidates["total_count"].max())
    print("평균 데이터 수:", round(candidates["total_count"].mean(), 2))

print("\n분석 완료!")
print("저장 위치:", OUTPUT)
