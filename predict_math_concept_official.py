
import joblib
from pathlib import Path
from scipy.sparse import hstack

# ==========================================
# 1. 경로 설정
# ==========================================

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"

# ==========================================
# 2. 공식 최종 모델 불러오기
# ==========================================

print("=" * 60)
print("          수학 개념 자동 분류 시스템")
print("=" * 60)

try:
    model = joblib.load(
        OUTPUT / "final_word_char_svm_model_official.pkl"
    )

    word_vectorizer = joblib.load(
        OUTPUT / "final_word_vectorizer_official.pkl"
    )

    char_vectorizer = joblib.load(
        OUTPUT / "final_char_vectorizer_official.pkl"
    )

except FileNotFoundError as e:
    print("모델 파일을 찾을 수 없습니다.")
    print("파일 위치:", e.filename)
    raise SystemExit(1)

print("공식 최종 모델 로드 완료!")
print("수학 문제를 입력하면 관련 성취기준 TOP 3를 보여줍니다.")
print("종료하려면 q를 입력하세요.")


# ==========================================
# 3. 문제 입력 및 예측
# ==========================================

while True:

    try:
        question = input("\n수학 문제 입력: ").strip()

        if question.lower() == "q":
            print("\n프로그램을 종료합니다.")
            break

        if not question:
            print("문제를 입력해 주세요.")
            continue

        # Word 특징 추출
        word_features = word_vectorizer.transform(
            [question]
        )

        # Character 특징 추출
        char_features = char_vectorizer.transform(
            [question]
        )

        # Word + Character 결합
        features = hstack(
            [word_features, char_features]
        ).tocsr()

        # 예측
        prediction = model.predict(features)[0]
        scores = model.decision_function(features)[0]

        # TOP 3
        top_indices = scores.argsort()[::-1][:3]
        classes = model.classes_

        # ==================================
        # 4. 결과 출력
        # ==================================

        print("\n" + "=" * 60)
        print("                    분류 결과")
        print("=" * 60)

        print("\n[최종 예측 성취기준]")
        print(prediction)

        print("\n[관련 성취기준 TOP 3]")

        for rank, index in enumerate(top_indices, start=1):

            print(f"\n{rank}위")
            print(classes[index])
            print(
                f"모델 결정 점수: {scores[index]:.4f}"
            )

        print("\n" + "-" * 60)
        print("※ 모델 결정 점수는 확률(%)이 아닙니다.")
        print("※ TOP 3는 모델의 결정 점수를 기준으로 한 순위입니다.")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\n\n프로그램을 종료합니다.")
        break

    except Exception as e:
        print("\n예측 중 오류가 발생했습니다.")
        print("오류 내용:", e)
