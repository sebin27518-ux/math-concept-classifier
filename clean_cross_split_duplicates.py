
import pandas as pd
from pathlib import Path

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"
INPUT = BASE / "output" / "math_all_categorized.csv"
OUTPUT = BASE / "output" / "math_all_categorized_deduplicated.csv"
REMOVED = BASE / "output" / "cross_split_removed_candidates.csv"

df = pd.read_csv(INPUT, encoding="utf-8-sig")

# Validation에서 제외할 중복 후보
remove_ids = [
    "S3_중등_3_015524",
    "S3_초등_6_017944",
    "S3_중등_3_015385",
    "S3_초등_3_018722",
]

# 해당 데이터가 실제로 존재하는지 확인
found_ids = set(df["source_data_name"].dropna().astype(str))
missing_ids = [x for x in remove_ids if x not in found_ids]

if missing_ids:
    print("오류: 다음 데이터명을 찾을 수 없습니다.")
    print(missing_ids)
    raise SystemExit

# Validation 데이터만 제외
mask = (
    df["split"].eq("Validation")
    & df["source_data_name"].astype(str).isin(remove_ids)
)

removed = df[mask].copy()
cleaned = df[~mask].copy()

# 결과 저장
cleaned.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
removed.to_csv(REMOVED, index=False, encoding="utf-8-sig")

print("===== 중복 후보 처리 결과 =====")
print("기존 데이터:", len(df))
print("제외한 데이터:", len(removed))
print("남은 데이터:", len(cleaned))

print("\n===== 제외 데이터 확인 =====")
print(
    removed[
        ["split", "source_data_name", "category", "question_text"]
    ].to_string(index=False)
)

print("\n===== 최종 데이터 분할 =====")
print(cleaned["split"].value_counts())

print("\n===== 영역별 데이터 =====")
print(pd.crosstab(cleaned["category"], cleaned["split"]))

print("\n저장 완료:")
print(OUTPUT)
print(REMOVED)
