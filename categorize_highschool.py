
import csv
import re
from pathlib import Path
from collections import Counter

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"
OUTPUT = BASE / "output"

INPUT = OUTPUT / "highschool_review.csv"

def classify_code(code):
    # 복소수
    if code == "10공수1-02-01":
        return "수와 연산"

    # 다항식, 방정식, 부등식
    if code.startswith("10공수1-01"):
        return "변화와 관계"

    if code.startswith("10공수1-02"):
        return "변화와 관계"

    # 경우의 수, 순열, 조합
    if code.startswith("10공수1-03"):
        return "자료와 가능성"

    # 좌표와 도형
    if code.startswith("10공수2-01"):
        return "도형과 측정"

    # 집합과 명제
    if code.startswith("10공수2-02"):
        return "집합과 논리"

    # 함수와 그래프
    if code.startswith("10공수2-03"):
        return "변화와 관계"

    return None


with open(INPUT, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

result = []
unknown = []
distribution = Counter()

for row in rows:
    label = row.get("label_2022", "")

    codes = re.findall(r"\[([^\]]+)\]", label)

    categories = []

    for code in codes:
        category = classify_code(code.strip())

        if category and category not in categories:
            categories.append(category)

    if categories:
        new_row = row.copy()
        new_row["category"] = " || ".join(categories)
        new_row["category_count"] = len(categories)

        result.append(new_row)

        for category in categories:
            distribution[category] += 1

    else:
        unknown.append(row)


# 분류 완료 데이터 저장
if result:
    with open(
        OUTPUT / "highschool_categorized.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=result[0].keys()
        )
        writer.writeheader()
        writer.writerows(result)


# 분류 실패 데이터 저장
if unknown:
    with open(
        OUTPUT / "highschool_unknown.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=unknown[0].keys()
        )
        writer.writeheader()
        writer.writerows(unknown)


print("===== 고등학교 분류 결과 =====")
print("전체 데이터:", len(rows))
print("분류 성공:", len(result))
print("분류 실패:", len(unknown))

print("\n===== 영역별 분포 =====")

for category, count in distribution.items():
    print(f"{category}: {count}건")

print("\n저장 완료!")
