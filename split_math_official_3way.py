
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import warnings

# ==========================================
# 1. 경로 및 설정
# ==========================================

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"

INPUT_FILE = OUTPUT / "math_modeling_dataset.csv"
CANDIDATE_FILE = OUTPUT / "concept_candidates.csv"

FINAL_FILE = OUTPUT / "math_concept_official_3way.csv"
QUARANTINE_FILE = OUTPUT / "math_concept_quarantine.csv"

RANDOM_STATE = 42
N_SPLITS = 5
MAX_SEEDS = 100

# ==========================================
# 2. 데이터 불러오기 및 99개 클래스 필터링
# ==========================================

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
candidates = pd.read_csv(CANDIDATE_FILE, encoding="utf-8-sig")

selected_labels = set(
    candidates["label_2022"].dropna().astype(str)
)

df["label_2022"] = df["label_2022"].astype(str)

df = df[
    (df["label_count"] == 1) &
    (df["label_2022"].isin(selected_labels)) &
    (df["question_text"].notna()) &
    (df["question_text"].astype(str).str.strip() != "")
].copy()

if df["label_2022"].nunique() != 99:
    raise ValueError(
        f"99개 클래스가 아닙니다: {df['label_2022'].nunique()}"
    )

# ==========================================
# 3. 질문 정규화
# ==========================================

df["normalized_question"] = (
    df["question_text"]
    .astype(str)
    .str.replace(r"\s+", "", regex=True)
)

# ==========================================
# 4. 공식 Training / Validation 분리
# ==========================================

official_train = df[df["split"] == "Training"].copy()
official_valid = df[df["split"] == "Validation"].copy()

print("===== 99개 클래스 필터링 =====")
print("전체:", len(df))
print("클래스:", df["label_2022"].nunique())
print("공식 Training:", len(official_train))
print("공식 Validation:", len(official_valid))

# ==========================================
# 5. 격리해야 할 질문 그룹 찾기
# ==========================================

# A. 공식 Training / Validation 간 중복
train_groups = set(official_train["normalized_question"])
valid_groups = set(official_valid["normalized_question"])

cross_overlap = train_groups & valid_groups

# B. 동일 질문에 서로 다른 라벨이 붙은 그룹
label_counts = (
    df.groupby("normalized_question")["label_2022"]
    .nunique()
)

conflict_groups = set(
    label_counts[label_counts > 1].index
)

# 두 조건 중 하나라도 해당하면 격리
quarantine_groups = cross_overlap | conflict_groups

quarantine = df[
    df["normalized_question"].isin(quarantine_groups)
].copy()

def get_quarantine_reason(question):
    reasons = []

    if question in cross_overlap:
        reasons.append("Training-Validation 중복")

    if question in conflict_groups:
        reasons.append("동일 질문의 상충 라벨")

    return " / ".join(reasons)

quarantine["quarantine_reason"] = (
    quarantine["normalized_question"]
    .map(get_quarantine_reason)
)

# 격리 데이터 제외
clean_train = official_train[
    ~official_train["normalized_question"].isin(
        quarantine_groups
    )
].copy()

clean_valid = official_valid[
    ~official_valid["normalized_question"].isin(
        quarantine_groups
    )
].copy()

print("\n===== 중복 및 상충 라벨 격리 =====")
print("공식 분할 간 중복 그룹:", len(cross_overlap))
print("상충 라벨 그룹:", len(conflict_groups))
print("전체 격리 그룹:", len(quarantine_groups))
print("격리 행:", len(quarantine))
print("남은 Training:", len(clean_train))
print("남은 Validation:", len(clean_valid))

# ==========================================
# 6. Training / Test 그룹 분할
# ==========================================

X = clean_train["question_text"].fillna("")
y = clean_train["label_2022"].astype(str)
groups = clean_train["normalized_question"]

all_labels = set(df["label_2022"].unique())

selected_split = None
selected_seed = None

# 모든 클래스가 Training과 Test 양쪽에
# 존재하는 분할을 탐색한다.
for seed in range(RANDOM_STATE, RANDOM_STATE + MAX_SEEDS):

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for train_idx, test_idx in splitter.split(
            X, y, groups
        ):
            train_part = clean_train.iloc[train_idx]
            test_part = clean_train.iloc[test_idx]

            train_labels = set(
                train_part["label_2022"].unique()
            )

            test_labels = set(
                test_part["label_2022"].unique()
            )

            if (
                train_labels == all_labels and
                test_labels == all_labels
            ):
                selected_split = (
                    train_part.copy(),
                    test_part.copy()
                )
                selected_seed = seed
                break

    if selected_split is not None:
        break

if selected_split is None:
    raise RuntimeError(
        "99개 클래스가 Training/Test 양쪽에 모두 포함되는 "
        "분할을 찾지 못했습니다. 클래스별 그룹 수를 확인해야 합니다."
    )

train_df, test_df = selected_split

# ==========================================
# 7. 최종 분할 이름 지정
# ==========================================

train_df["split"] = "Training"
clean_valid["split"] = "Validation"
test_df["split"] = "Test"

final_df = pd.concat(
    [train_df, clean_valid, test_df],
    ignore_index=True
)

# ==========================================
# 8. 최종 중복 검사
# ==========================================

train_set = set(train_df["normalized_question"])
valid_set = set(clean_valid["normalized_question"])
test_set = set(test_df["normalized_question"])

overlap_tv = train_set & valid_set
overlap_tt = train_set & test_set
overlap_vt = valid_set & test_set

print("\n===== 최종 중복 검사 =====")
print("Training / Validation:", len(overlap_tv))
print("Training / Test:", len(overlap_tt))
print("Validation / Test:", len(overlap_vt))

if overlap_tv or overlap_tt or overlap_vt:
    raise RuntimeError("분할 간 중복이 발견되었습니다.")

# ==========================================
# 9. 클래스 분포 검사
# ==========================================

print("\n===== 최종 분할 결과 =====")
print(final_df["split"].value_counts())

print("\n===== 분할별 클래스 수 =====")

for name, part in final_df.groupby("split"):
    print(
        f"{name}: "
        f"{part['label_2022'].nunique()}개 클래스"
    )

print("\n===== 클래스별 데이터 수 =====")

class_distribution = (
    final_df.groupby(["split", "label_2022"])
    .size()
    .unstack(fill_value=0)
)

print(class_distribution.describe().round(2))

# ==========================================
# 10. 저장
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=True)

final_df.to_csv(
    FINAL_FILE,
    index=False,
    encoding="utf-8-sig"
)

quarantine.to_csv(
    QUARANTINE_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 저장 완료 =====")
print("최종 데이터:", FINAL_FILE)
print("격리 데이터:", QUARANTINE_FILE)
print("사용한 Random State:", selected_seed)
