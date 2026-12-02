
import json
import zipfile
import csv
from pathlib import Path
from collections import Counter

# ==========================================
# 1. 폴더 위치 설정
# ==========================================

BASE_DIR = Path.home() / "OneDrive" / "Desktop" / "math_data"

TRAIN_DIR = BASE_DIR / "Training"
VALID_DIR = BASE_DIR / "Validation"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. JSON 데이터에서 텍스트 추출
# ==========================================

def extract_text(data, target_name):
    texts = []

    learning_data = data.get("learning_data_info") or []

    for item in learning_data:
        if item.get("class_name") == target_name:

            for info in item.get("class_info_list", []):
                text = info.get("text_description", "").strip()

                if text and text not in texts:
                    texts.append(text)

    return " ".join(texts)


def extract_json(data, split, zip_name, json_name):

    raw_info = data.get("raw_data_info", {})
    source_info = data.get("source_data_info", {})

    # 2022 개정 교육과정 성취기준
    standards = source_info.get(
        "2022_achievement_standard", []
    )

    standards = [
        str(x).strip()
        for x in standards
        if x and str(x).strip()
    ]

    # 문항 텍스트 추출
    text_question = extract_text(
        data, "문항(텍스트)"
    )

    # 문항 이미지에 포함된 텍스트 추출
    image_question = extract_text(
        data, "문항(이미지)"
    )

    # 텍스트와 이미지 설명을 결합
    questions = []

    for text in [text_question, image_question]:
        if text and text not in questions:
            questions.append(text)

    question_text = " ".join(questions)

    # 라벨이 여러 개인 경우 모두 보존
    label = " || ".join(standards)

    return {
        "split": split,
        "source_zip": zip_name,
        "json_file": json_name,
        "source_data_name": source_info.get(
            "source_data_name", ""
        ),
        "school": raw_info.get("school", ""),
        "grade": raw_info.get("grade", ""),
        "semester": raw_info.get("semester", ""),
        "revision_year": raw_info.get("revision_year", ""),
        "question_text": question_text,
        "text_question": text_question,
        "image_question": image_question,
        "label_2022": label,
        "label_count": len(standards),
        "difficulty": source_info.get(
            "level_of_difficulty", ""
        ),
        "problem_type": source_info.get(
            "types_of_problems", ""
        ),
        "usable_single_label": (
            bool(question_text) and len(standards) == 1
        )
    }


# ==========================================
# 3. ZIP 내부 JSON 전체 읽기
# ==========================================

def process_folder(folder, split):

    rows = []

    zip_files = list(folder.rglob("*.zip"))

    print(f"\n[{split}] 발견된 ZIP 파일: {len(zip_files)}개")

    for zip_path in zip_files:

        print(f"처리 중: {zip_path.name}")

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:

                json_files = [
                    name for name in zf.namelist()
                    if name.lower().endswith(".json")
                ]

                for json_name in json_files:

                    try:
                        content = zf.read(json_name)

                        data = json.loads(
                            content.decode("utf-8-sig")
                        )

                        row = extract_json(
                            data,
                            split,
                            zip_path.name,
                            json_name
                        )

                        rows.append(row)

                    except Exception as e:
                        print(
                            f"JSON 오류: {json_name} / {e}"
                        )

        except Exception as e:
            print(f"ZIP 오류: {zip_path.name} / {e}")

    return rows


# ==========================================
# 4. Training / Validation 처리
# ==========================================

train_rows = process_folder(
    TRAIN_DIR, "Training"
)

valid_rows = process_folder(
    VALID_DIR, "Validation"
)

all_rows = train_rows + valid_rows

# ==========================================
# 5. CSV 저장
# ==========================================

if all_rows:

    fieldnames = list(all_rows[0].keys())

    def save_csv(filename, rows):

        path = OUTPUT_DIR / filename

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(rows)

        print(f"저장 완료: {path}")

    save_csv("math_train_raw.csv", train_rows)

    save_csv(
        "math_validation_raw.csv",
        valid_rows
    )

    save_csv("math_all_raw.csv", all_rows)

    # ======================================
    # 6. 2022 성취기준별 데이터 개수
    # ======================================

    label_counts = Counter(
        row["label_2022"]
        for row in all_rows
        if row["label_2022"]
    )

    label_path = (
        OUTPUT_DIR / "label_distribution_2022.csv"
    )

    with open(
        label_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["성취기준_라벨", "데이터_개수"])

        for label, count in label_counts.most_common():
            writer.writerow([label, count])

    # ======================================
    # 7. 결과 출력
    # ======================================

    usable = sum(
        row["usable_single_label"]
        for row in all_rows
    )

    print("\n========== 최종 결과 ==========")
    print(f"Training 데이터: {len(train_rows)}개")
    print(f"Validation 데이터: {len(valid_rows)}개")
    print(f"전체 데이터: {len(all_rows)}개")
    print(f"고유 성취기준: {len(label_counts)}개")
    print(f"단일 라벨 사용 가능 데이터: {usable}개")
    print(f"결과 저장 위치: {OUTPUT_DIR}")

else:
    print("데이터가 없습니다. 폴더 위치를 확인해 주세요.")
