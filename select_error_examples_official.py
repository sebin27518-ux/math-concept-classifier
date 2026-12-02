
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"

DATA_PATH = OUTPUT / "test_error_examples_official.csv"

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

# 실제 정답과 예측 결과 조합별 오답 개수
pairs = (
    df.groupby(["label_2022", "predicted_label"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

# 가장 빈번한 혼동 조합 10개에서 각각 1개 선정
selected = []

for _, pair in pairs.head(10).iterrows():
    candidates = df[
        (df["label_2022"] == pair["label_2022"]) &
        (df["predicted_label"] == pair["predicted_label"])
    ]

    sample = candidates.sample(n=1, random_state=42)
    selected.append(sample)

result = pd.concat(selected, ignore_index=True)

# 보고서 분석에 필요한 열만 정리
result = result[
    ["question_text", "label_2022", "predicted_label"]
]

result.insert(0, "example_number", range(1, len(result) + 1))

result.to_csv(
    OUTPUT / "representative_10_errors_official.csv",
    index=False,
    encoding="utf-8-sig"
)

print("===== 대표 오답 10개 선정 완료 =====")

for _, row in result.iterrows():
    print(f"\n[{row['example_number']}]")
    print(f"문제: {row['question_text']}")
    print(f"실제 정답: {row['label_2022']}")
    print(f"모델 예측: {row['predicted_label']}")

print("\n저장 완료:")
print(OUTPUT / "representative_10_errors_official.csv")
