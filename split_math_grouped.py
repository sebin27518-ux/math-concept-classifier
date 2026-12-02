
import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"

INPUT = BASE / "output" / "math_modeling_dataset.csv"
OUTPUT = BASE / "output" / "math_grouped_dataset.csv"

df = pd.read_csv(INPUT, encoding="utf-8-sig")

# 문제 문장 정규화
def normalize(text):
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", "", str(text))

df["normalized_question"] = df["question_text"].apply(normalize)

# 빈 문장 검사
if df["normalized_question"].eq("").any():
    raise ValueError("빈 문제 문장이 있습니다.")

# 동일 문장을 하나의 그룹으로 묶어 5개 Fold로 분할
sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, valid_idx = next(
    sgkf.split(
        df,
        y=df["category"],
        groups=df["normalized_question"]
    )
)

train_df = df.iloc[train_idx].copy()
valid_df = df.iloc[valid_idx].copy()

train_df["split"] = "Training"
valid_df["split"] = "Validation"

final_df = pd.concat(
    [train_df, valid_df],
    ignore_index=True
)

# 중복 문장 누수 재검사
train_groups = set(train_df["normalized_question"])
valid_groups = set(valid_df["normalized_question"])

overlap = train_groups & valid_groups

print("===== 그룹 단위 분할 결과 =====")
print("전체 데이터:", len(final_df))
print("Training:", len(train_df))
print("Validation:", len(valid_df))

print("\n===== 영역별 분포 =====")
print(pd.crosstab(final_df["category"], final_df["split"]))

print("\n===== 데이터 누수 검사 =====")
print("Training 고유 문제:", len(train_groups))
print("Validation 고유 문제:", len(valid_groups))
print("중복 문장 수:", len(overlap))

# 결과 저장
if len(overlap) == 0:
    final_df.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )
    print("\n데이터 누수 없음. 파일 저장 완료!")
    print(OUTPUT)
else:
    print("\n중복 문장이 발견되어 저장하지 않았습니다.")
