
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# ==========================================
# 1. 경로 및 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

DATA_PATH = OUTPUT_DIR / "math_concept_official_3way.csv"

VOCAB_PATH = OUTPUT_DIR / "vocab_official.json"
STATS_PATH = OUTPUT_DIR / "vocab_stats_official.json"
EXAMPLES_PATH = OUTPUT_DIR / "tokenization_examples_official.csv"

MIN_FREQ = 2

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

# 한글, 영어, 숫자, 수학 기호 및 기타 문장부호 분리
TOKEN_PATTERN = re.compile(
    r"[가-힣]+|[A-Za-z]+|[0-9]+|[+\-*/=<>≤≥≠×÷√π∠△□]+|[^\s]"
)


def tokenize(text):
    """문장을 토큰 단위로 분리한다."""
    if pd.isna(text):
        return []

    return TOKEN_PATTERN.findall(str(text))


# ==========================================
# 2. 데이터 불러오기
# ==========================================

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

train_df = df[df["split"] == "Training"].copy()
valid_df = df[df["split"] == "Validation"].copy()

print("===== 데이터 확인 =====")
print(f"전체 데이터: {len(df):,}")
print(f"Training: {len(train_df):,}")
print(f"Validation: {len(valid_df):,}")

if len(train_df) == 0 or len(valid_df) == 0:
    raise ValueError("Training 또는 Validation 데이터가 없습니다.")

# ==========================================
# 3. Training 데이터로 어휘 사전 구축
# ==========================================

token_counter = Counter()

for text in train_df["question_text"]:
    tokens = tokenize(text)
    token_counter.update(tokens)

# 최소 빈도 조건 적용
filtered_tokens = [
    (token, count)
    for token, count in token_counter.items()
    if count >= MIN_FREQ
]

# 빈도 내림차순, 동일 빈도에서는 토큰 사전순
filtered_tokens.sort(key=lambda x: (-x[1], x[0]))

# 특수 토큰 먼저 등록
token_to_id = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1
}

for token, _ in filtered_tokens:
    if token not in token_to_id:
        token_to_id[token] = len(token_to_id)

# ==========================================
# 4. Validation OOV 측정
# ==========================================

valid_total_tokens = 0
valid_oov_tokens = 0
valid_oov_types = set()

for text in valid_df["question_text"]:
    tokens = tokenize(text)
    valid_total_tokens += len(tokens)

    for token in tokens:
        if token not in token_to_id:
            valid_oov_tokens += 1
            valid_oov_types.add(token)

oov_rate = (
    valid_oov_tokens / valid_total_tokens
    if valid_total_tokens > 0 else 0
)

# ==========================================
# 5. vocab.json 저장
# ==========================================

vocab_data = {
    "special_tokens": {
        "PAD": PAD_TOKEN,
        "UNK": UNK_TOKEN
    },
    "min_frequency": MIN_FREQ,
    "vocab_size": len(token_to_id),
    "token_to_id": token_to_id
}

with open(VOCAB_PATH, "w", encoding="utf-8") as f:
    json.dump(vocab_data, f, ensure_ascii=False, indent=2)

# ==========================================
# 6. 통계 저장
# ==========================================

stats = {
    "dataset": DATA_PATH.name,
    "training_documents": int(len(train_df)),
    "validation_documents": int(len(valid_df)),
    "min_frequency": MIN_FREQ,
    "training_unique_tokens_before_filter": len(token_counter),
    "training_tokens_after_filter": len(filtered_tokens),
    "vocab_size_including_special_tokens": len(token_to_id),
    "training_total_tokens": int(sum(
        len(tokenize(text)) for text in train_df["question_text"]
    )),
    "validation_total_tokens": valid_total_tokens,
    "validation_oov_tokens": valid_oov_tokens,
    "validation_oov_types": len(valid_oov_types),
    "validation_oov_rate": oov_rate,
    "validation_oov_percentage": oov_rate * 100
}

with open(STATS_PATH, "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)

# ==========================================
# 7. 토큰 및 ID 변환 예시 3개
# ==========================================

example_rows = []

example_df = valid_df.head(3)

for index, row in enumerate(
    example_df.itertuples(index=False),
    start=1
):
    tokens = tokenize(row.question_text)

    token_ids = [
        token_to_id.get(token, token_to_id[UNK_TOKEN])
        for token in tokens
    ]

    example_rows.append({
        "example": index,
        "question_text": row.question_text,
        "tokens": json.dumps(tokens, ensure_ascii=False),
        "token_ids": json.dumps(token_ids, ensure_ascii=False),
        "label": row.label_2022
    })

pd.DataFrame(example_rows).to_csv(
    EXAMPLES_PATH,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 8. 결과 출력
# ==========================================

print("\n===== 어휘 사전 구축 결과 =====")
print(f"최소 빈도: {MIN_FREQ}")
print(f"필터링 전 고유 토큰: {len(token_counter):,}")
print(f"필터링 후 토큰: {len(filtered_tokens):,}")
print(f"특수 토큰 포함 어휘 크기: {len(token_to_id):,}")

print("\n===== Validation OOV 분석 =====")
print(f"Validation 전체 토큰: {valid_total_tokens:,}")
print(f"OOV 토큰 수: {valid_oov_tokens:,}")
print(f"고유 OOV 종류: {len(valid_oov_types):,}")
print(f"OOV 비율: {oov_rate * 100:.4f}%")

print("\n===== 저장 완료 =====")
print(VOCAB_PATH)
print(STATS_PATH)
print(EXAMPLES_PATH)
