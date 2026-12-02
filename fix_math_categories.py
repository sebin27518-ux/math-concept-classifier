
import csv
import re
from pathlib import Path
from collections import Counter

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"
OUTPUT = BASE / "output"

INPUT = OUTPUT / "math_all_raw.csv"

CATEGORY_MAP = {
    "01": "수와 연산",
    "02": "변화와 관계",
    "03": "도형과 측정",
    "04": "자료와 가능성"
}

with open(INPUT, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

result = []
unclassified = []
distribution = Counter()

for row in rows:

    label = row["label_2022"]

    # 초등학교 및 중학교 코드
    basic_codes = re.findall(
        r"\[(?:4|6|9)수(01|02|03|04)-\d+\]",
        label
    )

    categories = list(dict.fromkeys(
        CATEGORY_MAP[c] for c in basic_codes
    ))

    if categories:

        new_row = row.copy()
        new_row["category"] = " || ".join(categories)
        new_row["category_count"] = len(categories)

        result.append(new_row)

        for category in categories:
            distribution[category] += 1

    else:
        # 아직 고등학교는 자동 분류하지 않고 보존
        unclassified.append(row)

# 전체 분류 결과 저장
if result:

    with open(
        OUTPUT / "math_categories.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=result[0].keys()
        )
        writer.writeheader()
        writer.writerows(result)

# 고등학교 및 미분류 데이터 별도 저장
if unclassified:

    with open(
        OUTPUT / "highschool_review.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=unclassified[0].keys()
        )
        writer.writeheader()
        writer.writerows(unclassified)

# 영역별 분포
with open(
    OUTPUT / "category_distribution.csv",
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.writer(f)
    writer.writerow(["category", "count"])

    for category, count in distribution.items():
        writer.writerow([category, count])

print("===== 수정 결과 =====")
print("전체 데이터:", len(rows))
print("초중학교 자동 분류:", len(result))
print("고등학교 검토 대상:", len(unclassified))

print("\n영역별 분포")

for category, count in distribution.items():
    print(category, count)

print("\n저장 완료!")
