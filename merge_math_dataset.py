
import csv
from pathlib import Path
from collections import Counter

BASE = Path.home() / "OneDrive" / "Desktop" / "math_data"
OUTPUT = BASE / "output"

# 통합할 파일
FILES = [
    OUTPUT / "math_categories.csv",
    OUTPUT / "highschool_categorized.csv"
]

all_rows = []
fieldnames = []

# 두 파일 읽기
for file_path in FILES:

    if not file_path.exists():
        raise FileNotFoundError(
            f"파일을 찾을 수 없습니다: {file_path}"
        )

    with open(file_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for field in reader.fieldnames:
            if field not in fieldnames:
                fieldnames.append(field)

        rows = list(reader)
        all_rows.extend(rows)

        print(f"{file_path.name}: {len(rows)}건")

# 분류 누락 검사
missing = [
    row for row in all_rows
    if not row.get("category", "").strip()
]

if missing:
    raise ValueError(
        f"분류가 누락된 데이터가 {len(missing)}건 있습니다."
    )

# 영역별 분포
distribution = Counter()

for row in all_rows:
    categories = row["category"].split(" || ")

    for category in categories:
        distribution[category] += 1

# 최종 데이터 저장
output_file = OUTPUT / "math_all_categorized.csv"

with open(
    output_file,
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(all_rows)

# 결과 확인
print("\n===== 최종 통합 결과 =====")
print("전체 데이터:", len(all_rows))
print("분류 누락:", len(missing))

print("\n===== 최종 영역별 분포 =====")

for category, count in distribution.items():
    print(f"{category}: {count}건")

print("\n저장 완료:", output_file)

if len(all_rows) == 18280 and not missing:
    print("\n최종 데이터 통합 성공!")
else:
    print("\n데이터 수를 확인해야 합니다.")
