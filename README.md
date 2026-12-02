# 수학 문제 텍스트 기반 성취기준 분류 시스템

## 1. 프로젝트 소개

## 1. 프로젝트 소개

수학 학원에서 학생들을 가르치면서 학생마다 어려움을 느끼는 개념과 단원이 서로 다르다는 것을 경험했습니다. 이러한 차이를 파악하고 학생에게 필요한 학습을 지원할 수 있는 방법에 관심을 가지면서 본 프로젝트를 시작하게 되었습니다.

학생의 취약 개념을 파악하기 위해서는 먼저 각 수학 문제가 어떤 개념 및 성취기준과 관련되어 있는지 분석할 필요가 있다고 생각했습니다.

이에 본 프로젝트에서는 AI-Hub의 한국어 수학 문제 개념 분류 데이터를 활용하여, 수학 문제의 텍스트를 분석하고 해당 문제에 적합한 성취기준을 자동으로 분류하는 NLP 모델을 구현했습니다.

궁극적으로는 이러한 분류 기술을 학생의 문제 풀이 기록 및 학습 결과와 연결하여, 학생별 취약 개념과 단원을 파악할 수 있는 교육 지원 시스템의 기초를 마련하는 것을 목표로 합니다.

- **프로젝트 유형:** 자연어처리 기반 다중 클래스 분류
- **데이터 출처:** AI-Hub 한국어 수학 문제 개념 분류
- **분류 클래스:** 99개
- **주요 기술:** Python, Scikit-learn, TF-IDF, LinearSVC
- **최종 모델:** Word TF-IDF + Character TF-IDF + LinearSVC

## 2. 데이터셋

### 2.1 데이터 출처

- **출처:** AI-Hub 한국어 수학 문제 개념 분류
- **원본 데이터:** Training 16,248개, Validation 2,032개
- **원본 데이터 합계:** 18,280개

원본 데이터에는 공식 Test 데이터가 제공되지 않았기 때문에, 원본 Training 데이터를 활용하여 별도의 Test 데이터를 구성하였습니다.

### 2.2 데이터 전처리

다음과 같은 과정을 거쳐 최종 분류 데이터셋을 구성하였습니다.

1. 원본 JSON 데이터에서 수학 문제와 성취기준 정보를 추출하였습니다.
2. 문제 텍스트가 비어 있는 데이터를 확인하고 처리하였습니다.
3. 단일 성취기준을 가진 문제를 선별하였습니다.
4. 최종 분류 대상인 99개 성취기준을 선정하였습니다.
5. 동일하거나 중복된 문제를 정규화된 텍스트를 기준으로 그룹화하였습니다.
6. 서로 다른 분할에 동일한 문제가 포함되지 않도록 중복 문제와 라벨 충돌 데이터를 별도로 제외하였습니다.
7. StratifiedGroupKFold를 활용하여 Training 데이터에서 Test 데이터를 분리하였습니다.

원본 데이터에 전처리 및 필터링 과정을 적용하여 최종 15,595개의 데이터셋을 구성하였습니다. 이 과정에서 중복 및 라벨 충돌이 확인된 153개 데이터는 별도로 제외하였으며, 단일 성취기준 선별과 분류 대상 클래스 선정 등의 과정을 거쳤습니다.

### 2.3 최종 데이터 분할

| 구분 | 데이터 수 | 비율 |
|---|---:|---:|
| Training | 11,046 | 70.8% |
| Validation | 1,787 | 11.5% |
| Test | 2,762 | 17.7% |
| **합계** | **15,595** | **100%** |

- Training: 모델 학습 및 Vocabulary 구축
- Validation: 모델 비교 및 최종 모델 설정 결정
- Test: 최종 모델의 성능 평가

Validation은 원본 AI-Hub Validation 데이터를 기반으로 구성하였으며, 해당 데이터에는 99개 중 57개 성취기준이 포함되어 있습니다.

Test 데이터는 원본 Training 데이터에서 그룹 단위로 분리하였으며, 99개 성취기준이 모두 포함되도록 구성하였습니다.

동일한 정규화 문제 텍스트가 Training, Validation, Test 사이에 중복되지 않도록 확인하였습니다.

원본 데이터는 용량 및 배포 문제로 GitHub에 포함하지 않습니다. 모델 재현을 위해서는 AI-Hub에서 원본 데이터를 다운로드하고 전처리 과정을 거쳐 최종 데이터셋을 준비해야 합니다.

## 3. Vocabulary 구축

과제 요구사항에 따라 Training 데이터만 사용하여 별도의 Vocabulary를 구축하였습니다.

### 3.1 Vocabulary 설정

- 최소 등장 빈도(Min Frequency): 2회
- 특수 토큰: PAD, UNK
- PAD ID: 0
- UNK ID: 1
- 최종 Vocabulary 크기: 10,389개
- Validation OOV 비율: 0.8952%

### 3.2 생성 파일

- `output/vocab_official.json`: Vocabulary 사전
- `output/vocab_stats_official.json`: Vocabulary 통계
- `output/tokenization_examples_official.csv`: 토큰화 예시

Vocabulary 구축에는 Training 데이터만 사용하여 Validation 및 Test 데이터로 인한 데이터 누수를 방지하였습니다.

별도의 Vocabulary 구축은 과제 요구사항을 충족하기 위한 과정이며, 최종 분류 모델은 Word 및 Character TF-IDF 벡터라이저를 사용합니다.

## 4. 모델 구조

최종 모델은 Word TF-IDF와 Character TF-IDF의 특징을 결합한 LinearSVC입니다.

### 4.1 Word TF-IDF

- Analyzer: `word`
- N-gram Range: `(1, 2)`
- Min DF: `2`
- Max Features: `50,000`
- Sublinear TF: `True`

Word TF-IDF는 단어 및 단어 조합의 특징을 추출합니다.

### 4.2 Character TF-IDF

- Analyzer: `char`
- N-gram Range: `(2, 5)`
- Min DF: `2`
- Max Features: `50,000`
- Sublinear TF: `True`

Character TF-IDF는 문자 단위의 특징을 추출하여 단어의 일부 표현이나 세부적인 문자 패턴을 반영합니다.

### 4.3 LinearSVC

- C: `1.0`
- Class Weight: `balanced`
- Random State: `42`

Word TF-IDF와 Character TF-IDF의 특징을 결합하여 LinearSVC에 입력합니다.

두 특징을 함께 사용함으로써 한국어 수학 문제의 단어 표현과 문자 패턴을 동시에 학습하도록 구성하였습니다.

## 5. 모델 비교 실험

동일한 Training 및 Validation 데이터 분할을 사용하여 세 가지 모델의 성능을 비교하였습니다.

- **A:** Word TF-IDF + Multinomial Naive Bayes
- **B:** Word TF-IDF + LinearSVC
- **C:** Word TF-IDF + Character TF-IDF + LinearSVC

### 5.1 모델별 성능

| 모델 | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| A. Naive Bayes | 56.35% | 45.60% | 54.17% |
| B. Word TF-IDF + LinearSVC | 66.26% | 67.23% | 70.19% |
| C. Word + Character TF-IDF + LinearSVC | **75.55%** | **74.89%** | **78.78%** |

Validation 데이터에는 57개 성취기준이 포함되어 있으므로 비교 실험의 Macro-F1 및 Weighted-F1은 해당 57개 성취기준을 기준으로 계산하였습니다. 단, Validation에 실제로 존재하는 57개 성취기준에 포함되지 않는 클래스로 예측한 결과는 F1 지표 집계에서 제외되며, Accuracy에서는 오답으로 반영됩니다. 따라서 F1 지표는 Validation에 존재하는 57개 성취기준을 기준으로 해석해야 합니다.

### 5.2 Character TF-IDF 추가 효과

모델 B와 C는 동일한 LinearSVC 설정을 사용하였으며, C 모델에는 Character TF-IDF 특징을 추가하였습니다.

모델 B와 C를 비교한 결과 다음과 같은 성능 향상을 확인하였습니다.

- Accuracy: 약 9.29%p 향상
- Macro-F1: 약 7.66%p 향상
- Weighted-F1: 약 8.59%p 향상

이를 통해 Character TF-IDF 특징을 추가하는 것이 한국어 수학 문제의 성취기준 분류 성능 향상에 기여했음을 확인하였습니다.

비교 실험 결과를 바탕으로 C 모델을 최종 모델로 선정하였습니다.

## 6. 최종 Test 평가

Validation 비교 실험을 통해 최종 모델을 결정한 후, Word 및 Character TF-IDF 벡터라이저는 Training 데이터만을 이용하여 학습하였습니다. 이후 학습된 벡터라이저를 Training, Validation, Test 데이터에 적용하였으며, LinearSVC 분류기는 Training과 Validation 데이터를 결합하여 학습하였습니다.

마지막으로 학습에 사용하지 않은 Test 데이터로 최종 성능을 평가하였습니다. Test 데이터는 TF-IDF 벡터라이저의 학습(fit)이나 LinearSVC 분류기의 학습 과정에 사용하지 않았으며, 최종 성능 평가에만 활용하였습니다.

### 6.1 최종 평가 결과

| 평가 지표 | 결과 |
|---|---:|
| Accuracy | **87.2194%** |
| Macro-F1 | **86.7286%** |
| Weighted-F1 | **87.1850%** |

- Test 데이터: 2,762개
- 정답 예측: 2,409개
- 오분류: 353개
- 오분류율: 12.78%

Test 데이터에는 99개 성취기준이 모두 포함되어 있습니다.

최종 평가 결과 Accuracy 87.22%를 달성하였습니다. 또한 Macro-F1과 Weighted-F1을 함께 확인하여 특정 성취기준에 치우치지 않는 분류 성능을 분석하였습니다.

Test 데이터는 최종 성능 평가에만 사용하였으며, Test 결과를 바탕으로 모델 설정을 추가 조정하지 않았습니다.

## 7. 오분류 분석

최종 Test 평가에서 발생한 353개의 오분류를 분석하였습니다.

대표적인 오분류 사례 10개를 선정하여 실제 성취기준과 모델 예측 결과를 비교하고, 오류 원인 및 개선 방향을 분석하였습니다.

주요 오분류 유형은 다음과 같습니다.

- 정수와 유리수의 계산과 제곱근의 계산처럼 서로 관련성이 높은 개념 사이의 혼동
- 방정식과 그 해의 뜻과 일차방정식 풀이 사이의 혼동
- 원의 현과 접선의 성질과 원주각의 성질 사이의 혼동
- 삼각비의 기본 개념과 삼각비 활용 문제 사이의 혼동
- 수식 및 그림, 도형의 시각적 정보가 중요한 문제의 분류 오류

이러한 결과는 서로 유사한 수학 용어와 표현을 사용하는 성취기준 사이에서 텍스트 기반 모델의 세부적인 개념 구분 능력이 제한될 수 있음을 보여줍니다.

또한 일부 문제는 그림이나 도형의 정보가 중요하지만, 본 프로젝트에서는 문제의 텍스트만을 입력으로 사용하였기 때문에 이미지에 포함된 정보가 충분히 반영되지 못하는 한계가 있습니다.

관련 분석 결과는 다음 파일에 저장되어 있습니다.

- `error_analysis_10_official.md`: 대표 오분류 사례 10개에 대한 상세 분석
- `output/test_error_examples_official.csv`: 오분류 사례 데이터
- `output/test_class_error_analysis_official.csv`: 클래스별 오분류 분석
- `output/test_confusion_pairs_official.csv`: 혼동이 자주 발생하는 성취기준 쌍
- `output/representative_10_errors_official.csv`: 대표 오분류 사례 10개

## 8. 신규 입력 예측

신규 입력 문제의 정답 성취기준은 각 문제에서 의도한 개념을 기준으로 직접 설정하였으며, 해당 결과는 공식 Test 데이터 평가와 구분되는 소규모 추가 확인 실험입니다. 학습된 최종 모델과 TF-IDF 벡터라이저를 불러와 직접 작성한 새로운 수학 문제 5개를 입력하고 성취기준을 예측하였습니다.

### 8.1 신규 입력 예측 결과

| 문제 유형 | 예측 결과 | 판정 |
|---|---|---|
| 일차방정식 풀이 | [10공수1-02-01] | 오답 |
| 삼각형의 넓이 | [6수03-14] | 정답 |
| 소수의 곱셈 | [6수01-15] | 오답 |
| 원의 넓이 | [6수03-16] | 정답 |
| 확률 계산 | [9수04-06] | 정답 |

- 신규 입력 문제: 5개
- 정답 예측: 3개
- 오분류: 2개
- 신규 입력 실험 정답률: 60%
- 결과 파일: `output/new_input_predictions_5.csv`

일차방정식 문제에서는 복소수의 성취기준을 예측하였으며, 소수의 곱셈 문제에서는 소수의 나눗셈 성취기준을 예측하는 오류가 발생하였습니다.

이러한 결과는 수학적 표현이나 숫자, 연산 기호가 유사한 문제 사이에서 모델이 정확한 개념을 구분하지 못할 수 있음을 보여줍니다.


## 9. 프로젝트 실행

### 9.1 개발 환경

- Python
- pandas
- NumPy
- Scikit-learn
- SciPy
- joblib

### 9.2 라이브러리 설치

```bash
pip install -r requirements.txt
```

### 9.3 원본 데이터부터 최종 데이터셋 생성

AI-Hub에서 Training 및 Validation 원본 데이터를 내려받아 프로젝트의 `Training/` 및 `Validation/` 폴더에 배치합니다. ZIP 파일은 압축을 풀지 않아도 됩니다. `extract_math_dataset.py`가 폴더 안의 ZIP 파일을 찾아 JSON을 읽습니다.

**경로 설정 주의:** 초기 전처리 스크립트 일부는 다음 경로를 기준으로 작성되어 있습니다.

```text
C:\Users\<사용자>\OneDrive\Desktop\math_data
```

따라서 Windows에서 재현할 때는 프로젝트 폴더를 `OneDrive/Desktop/math_data`에 두어야 합니다. 다른 위치나 운영체제에서 실행하려면 각 초기 전처리 스크립트의 `BASE` 또는 `BASE_DIR` 경로를 실제 프로젝트 위치에 맞게 수정해야 합니다. 반면 최종 분할·Vocabulary·모델 스크립트는 `__file__`을 기준으로 경로를 계산합니다.

프로젝트 루트(`math_data/`)에서 다음 순서로 실행합니다.

**1단계. 원본 JSON 추출**

```bash
python extract_math_dataset.py
```

주요 생성 파일: `output/math_train_raw.csv`, `output/math_validation_raw.csv`, `output/math_all_raw.csv`

**2단계. 수학 영역 분류 및 고등학교 데이터 처리**

```bash
python fix_math_categories.py
```

생성 파일: `output/math_categories.csv`, `output/highschool_review.csv`

`highschool_review.csv`의 고등학교 성취기준은 분류 규칙을 확인한 뒤 다음 스크립트로 처리합니다.

```bash
python categorize_highschool.py
```

생성 파일: `output/highschool_categorized.csv` 및 `output/highschool_unknown.csv`

`highschool_unknown.csv`에 미분류 데이터가 남아 있는지 확인하고, 분류가 누락된 상태로 다음 단계에 진행하지 않습니다.

**3단계. 영역 분류 데이터 통합 및 중복 처리**

```bash
python merge_math_dataset.py
python clean_cross_split_duplicates.py
python prepare_modeling_dataset.py
```

주요 생성 파일:
- `output/math_all_categorized.csv`
- `output/math_all_categorized_deduplicated.csv`
- `output/math_modeling_dataset.csv`
- `output/excluded_missing_question.csv`

**4단계. 성취기준 후보 선정**

```bash
python split_math_grouped.py
python analyze_concept_distribution.py
python select_concept_candidates.py
```

이 단계에서는 정규화된 문제 문장을 그룹으로 묶어 탐색용 Training/Validation 분할을 만들고, 성취기준별 데이터 수를 확인하여 최종 분류 후보를 선정합니다. `split_math_grouped.py`의 결과는 후보 분포 확인에 사용하며, 최종 공식 3-way 분할은 다음 단계에서 별도로 생성합니다.

**5단계. 최종 Training / Validation / Test 데이터 생성**

```bash
python split_math_official_3way.py
```

주요 생성 파일:
- `output/math_concept_official_3way.csv`
- `output/math_concept_quarantine.csv`

이 스크립트는 최종 99개 성취기준을 필터링하고, Training/Validation 사이의 중복 문제 및 상충 라벨 문제를 격리한 뒤 Training에서 그룹 단위 Test를 분리합니다. 최종 데이터 수와 분할별 클래스 수가 보고서의 값과 일치하는지 확인합니다.

### 9.4 Vocabulary 구축

```bash
python build_vocab_official.py
```

다음 파일이 생성됩니다.

- `output/vocab_official.json`
- `output/vocab_stats_official.json`
- `output/tokenization_examples_official.csv`

### 9.5 A/B/C 모델 비교 실험

```bash
python compare_models_abc_official.py
```

Validation 데이터를 이용하여 A/B/C 모델을 비교하고, 비교 지표와 예측 결과를 `output/abc_model_comparison_official.csv`, `output/abc_validation_predictions_official.csv`에 저장합니다.

### 9.6 최종 모델 학습 및 Test 평가

```bash
python train_final_official.py
```

이 스크립트는 Word 및 Character TF-IDF 벡터라이저를 Training 데이터에만 fit하고, LinearSVC 분류기는 Training과 Validation 데이터를 결합하여 학습합니다. Test 데이터는 최종 평가에만 사용합니다. 모델, 벡터라이저, 지표 및 Test 예측 결과가 `output/`에 저장됩니다.

### 9.7 Test 오류 분석

```bash
python analyze_test_errors_official.py
python select_error_examples_official.py
```

클래스별 오류, 혼동 쌍, 오분류 예시 및 대표 오분류 10개를 생성합니다. 대표 사례의 해석 문서는 실제 결과를 확인한 뒤 `error_analysis_10_official.md`에 정리합니다.

### 9.8 신규 입력 예측

```bash
python predict_math_concept_official.py
```

저장된 최종 모델과 두 벡터라이저를 불러온 뒤 수학 문제를 입력하면 예측 성취기준과 관련 성취기준 TOP 3를 확인할 수 있습니다. 종료하려면 `q`를 입력합니다.

**재현 시 확인 사항:** 위 순서는 현재 코드의 파일 의존 관계를 기준으로 정리한 것입니다. 특히 고등학교 성취기준 검토 및 `highschool_unknown.csv` 확인은 자동 실행만으로 끝나는 단계가 아니므로, 해당 결과를 확인한 뒤 다음 단계로 진행해야 합니다. 기존 `output/` 파일을 보존하려면 재실행 전에 별도 백업하는 것을 권장합니다.

## 10. 주요 파일

### 10.1 주요 Python 코드

| 파일명 | 설명 |
|---|---|
| `split_math_official_3way.py` | 공식 데이터 기반 Training, Validation, Test 분할 |
| `build_vocab_official.py` | Training 데이터 기반 Vocabulary 구축 |
| `compare_models_abc_official.py` | A/B/C 모델 비교 실험 |
| `train_final_official.py` | 최종 모델 학습 및 Test 평가 |
| `analyze_test_errors_official.py` | Test 오분류 분석 |
| `select_error_examples_official.py` | 대표 오분류 사례 선정 |
| `predict_math_concept_official.py` | 신규 수학 문제 성취기준 예측 |

### 10.2 주요 데이터 및 결과 파일

**데이터셋 및 Vocabulary**

- `output/math_concept_official_3way.csv`
- `output/math_concept_quarantine.csv`
- `output/vocab_official.json`
- `output/vocab_stats_official.json`
- `output/tokenization_examples_official.csv`

**모델 비교 및 최종 평가**

- `output/final_model_metrics_official.csv`
- `output/final_classification_report_official.csv`
- `output/final_test_predictions_official.csv`

**오분류 분석**

- `error_analysis_10_official.md`
- `output/test_class_error_analysis_official.csv`
- `output/test_confusion_pairs_official.csv`
- `output/test_error_examples_official.csv`
- `output/representative_10_errors_official.csv`

**신규 입력 예측**

- `output/new_input_predictions_5.csv`

**최종 모델 파일**

- `output/final_word_char_svm_model_official.pkl`
- `output/final_word_vectorizer_official.pkl`
- `output/final_char_vectorizer_official.pkl`

원본 데이터와 대용량 모델 파일은 저장소 용량 및 배포 문제로 GitHub에 포함하지 않을 수 있습니다. 해당 파일이 없는 경우에는 데이터 준비 및 모델 학습 과정을 먼저 수행해야 합니다.

## 11. 한계 및 향후 개선 방향

현재 프로젝트는 한국어 수학 문제의 텍스트만을 활용하여 성취기준을 분류한다는 점에서 다음과 같은 한계가 있습니다.

- 서로 유사한 수학 성취기준 사이에서 오분류가 발생할 수 있습니다.
- 일부 데이터는 복수의 성취기준을 포함하지만, 최종 모델은 단일 라벨 분류 방식으로 학습하였습니다.
- 문제에 포함된 그래프나 도형 등 시각적 정보는 텍스트만으로 충분히 반영하기 어렵습니다.
- 새로운 유형의 문제에 대해서는 예측 성능이 낮아질 수 있습니다.
- TF-IDF 기반 모델은 단어와 문자 패턴을 중심으로 학습하기 때문에 문장 전체의 의미와 수학적 추론 과정을 깊이 이해하는 데 한계가 있습니다.

향후에는 다음과 같은 방향으로 프로젝트를 확장할 수 있습니다.

1. 다중 라벨 분류 방식을 적용하여 여러 성취기준을 포함하는 문제를 처리합니다.
2. BERT와 같은 문맥 기반 언어 모델을 적용하여 문장 의미를 더 잘 반영합니다.
3. 이미지 및 도형 정보를 함께 활용하는 멀티모달 분류 모델을 구현합니다.
4. 학생의 실제 문제 풀이 기록과 연계하여 취약 개념을 분석하고 맞춤형 학습 추천 시스템으로 확장합니다.

## 12. 프로젝트 의의

본 프로젝트에서는 한국어 수학 문제를 대상으로 데이터 전처리부터 Vocabulary 구축, TF-IDF 특징 추출, 모델 비교, 최종 학습 및 평가까지 자연어처리 기반 분류 시스템의 전체 과정을 구현하였습니다.

특히 Word TF-IDF와 Character TF-IDF를 결합한 모델을 통해 최종 Test Accuracy 87.22%를 달성하였습니다.

또한 모델의 전체 성능뿐만 아니라 오분류 사례와 신규 입력 예측 결과를 분석하여 모델의 활용 가능성과 한계를 함께 확인하였습니다.

본 프로젝트는 수학 문제를 성취기준별로 자동 분류함으로써 문제와 관련된 학습 개념을 효율적으로 파악할 수 있도록 했다는 점에서 의의가 있습니다. 또한 향후 학생의 문제 풀이 기록 및 학습 이력과 연계하여 취약 개념을 진단하고, 학생별 맞춤형 교육 서비스를 제공하는 시스템으로 확장할 수 있는 기초를 마련했다는 점에서도 의미가 있습니다.