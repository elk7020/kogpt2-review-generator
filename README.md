# 정보보호

## KoGPT2 감정 조건부 리뷰 생성

22조 기계학습 미니 프로젝트. 한국어 사전학습 언어모델 KoGPT2를 NSMC 영화 리뷰에 파인튜닝하여, 긍정(1) 또는 부정(0) 조건으로 리뷰 문장을 생성합니다. 현재 구현은 두 감정을 선택하는 방식이며 1~5점 각각을 제어하는 모델은 아닙니다.

## 구현

- 긍정은 `<unused0>`, 부정은 `<unused1>`을 문장 앞에 붙여 학습합니다.
- 학습 파일 앞 30,000행 중 유효한 29,999개 리뷰를 사용합니다. 최대 64토큰, 배치 32, AdamW 학습률 3e-5, 2 epochs입니다.
- 한 번에 10개 후보를 생성하여 중복·노이즈 필터를 통과한 리뷰 5개를 반환합니다. 최대 5회 재시도하며 조건에 따라 5개보다 적을 수 있습니다.
- 시작 문구는 11개 선택지 중 7개가 빈 문자열, 4개가 감정별 키워드입니다. 한 생성 배치가 같은 시작 문구를 공유할 수 있습니다.

| 생성 변수 | 값 | 역할 |
| --- | ---: | --- |
| temperature | 0.88 | 다음 토큰의 확률 분포를 조절 |
| top_p | 0.92 | 누적 확률에 따라 후보 토큰 범위를 제한 |
| top_k | 0 | 고정 개수 후보 제한을 사용하지 않음 |
| min_new_tokens / max_new_tokens | 5 / 50 | 생성 길이 범위 |
| repetition_penalty | 1.2 | 이미 등장한 토큰의 반복을 억제 |
| no_repeat_ngram_size | 3 | 같은 3토큰 묶음 반복을 제한 |

이 값들은 토큰 선택과 생성 방식을 조절하며 감정 일치나 문장 자연스러움을 보장하지 않습니다.

## 실행

검증 환경: Windows, Python 3.12.2, PyTorch 2.12.0+cpu, Transformers 5.22.1, CPU 4스레드.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`data/`에 NSMC 학습·테스트 파일이 포함되어 있습니다. `models/README.md`에 따라 제공된 체크포인트를 `models/kogpt2_nsmc_model/`에 넣은 후 실행합니다.

```powershell
.venv\Scripts\python.exe -X utf8 generate_kogpt2.py
```

입력은 `1` 긍정, `0` 부정, `q` 종료입니다. 모델은 자동으로 사용 가능한 CUDA 또는 CPU를 선택합니다. 모델이 다른 위치에 있다면 PowerShell에서 실행 전에 지정합니다.

```powershell
$env:KOGPT2_MODEL_DIR = "D:\models\kogpt2_nsmc_model"
```

Linux/macOS에서는 가상환경 Python 경로가 `.venv/bin/python`입니다. 해당 운영체제와 CUDA 환경은 이번에 별도로 검증하지 않았습니다.

## 학습

```powershell
.venv\Scripts\python.exe -X utf8 train_kogpt2.py
```

처음에는 Hugging Face에서 기반 모델을 다운로드하므로 인터넷 연결이 필요합니다. 학습 결과는 `models/kogpt2_nsmc_model/` 또는 지정한 `KOGPT2_MODEL_DIR`에 저장합니다. 제공 체크포인트의 전체 학습 로그는 확보되지 않았으며 새로 학습한 모델이 발표 결과와 동일하다고 볼 수 없습니다.

## 평가 결과

2026-11-29 제공 체크포인트로 실행한 기록입니다. 재학습한 모델의 결과가 아닙니다.

| 항목 | 결과 | 해석 |
| --- | ---: | --- |
| 정답 감정 조건 퍼플렉서티 | 55.53 | 공식 테스트 표본 400개, 7,832개 토큰 |
| 반대 감정 조건 퍼플렉서티 | 63.80 | 같은 모델에서 조건만 반대로 입력 |
| 정답 조건 선호율 | 87.0% (348/400) | 정답 조건의 문장 우도가 더 높은 비율 |
| 생성 감정 일치율 | 79% (79/100) | AI 단일 판정, 사람 평가 아님 |
| 생성 자연스러움 | 3.82/5 | AI 단일 판정의 주관적 점수 |
| 리뷰 5개 생성 시간 | 평균 2.21초 | CPU 4스레드, 20회, 로딩·워밍업 제외 |

공식 테스트 표본은 전체 학습 파일과 텍스트가 완전히 같은 문장 및 테스트 내부 중복을 제외하고 감정별 200개씩 추출했습니다. 생성 평가는 시작 문구를 빈 문자열로 고정하고 원래 후보 필터를 유지했습니다. 정답 조건 선호율은 분류 정확도나 생성 감정 일치율과 다릅니다. 학습 전 모델과의 비교는 하지 않았습니다.

재실행:

```powershell
.venv\Scripts\python.exe -X utf8 -u evaluation/evaluate_kogpt2.py
```

새 객관 지표와 생성 결과는 `results/latest/`에 저장됩니다. 이 스크립트는 AI 감정 판정이나 자연스러움 채점을 자동 실행하지 않습니다. 기존 AI 판정은 `results/evaluation_2026-11-29/ai_rated_samples.json`에 별도로 보존되어 있습니다.

## 실제 시연

![긍정·부정 입력의 실제 실행 화면](results/demo_2026-11-30/actual_console.png)

2026-11-30 실행에서 긍정과 부정 각각 seed 42를 사용했습니다. 캡처에는 실제 생성 문구와 경고가 포함되어 있습니다. 함께 포함한 콘솔 기록은 개인 PC의 모델 경로 한 곳만 상대 경로로 치환했고 생성 문구는 수정하지 않았습니다.

## 현재 한계

반대 감정이나 혼합 감정, 초성·비속어, 어색한 문장이 나올 수 있습니다. 평가한 100개 중 자모 포함 문장은 41개였고, 생성 문장 완전 일치 중복은 0개, 전체 학습 파일과 완전 일치는 1개였습니다. 유사 문장 중복은 측정하지 않았습니다. 평가는 소규모 표본과 단일 AI 판정이며 제공 체크포인트의 전체 학습 이력은 확인되지 않았습니다.

## 저장소 구성

```text
train_kogpt2.py              학습 코드
generate_kogpt2.py           콘솔 생성 프로그램
requirements.txt            검증한 주요 의존성
data/                       NSMC 학습·테스트 파일, 출처와 해시
models/                     체크포인트 배치 안내와 해시 (가중치 별도)
evaluation/                 추가 평가 실행 코드
results/                    기존 평가와 실제 시연 결과
docs/                       공유용 사본 수정 내역
licenses/                   외부 모델 라이선스
```

## 출처

- 데이터: [e9t/nsmc](https://github.com/e9t/nsmc), CC0 1.0.
- 기반 모델: [SKT-AI/KoGPT2](https://github.com/SKT-AI/KoGPT2), CC BY-NC-SA 4.0. 기반 모델 제공자와 본 프로젝트를 구분합니다.
- 초기 RNN/LSTM 학습 참고: [WegraLee/deep-learning-from-scratch-2](https://github.com/WegraLee/deep-learning-from-scratch-2). 해당 저장소 코드를 이 KoGPT2 패키지에 복사하지 않았습니다.
- 계정: [elk7020](https://github.com/elk7020).

외부 데이터와 모델의 출처·라이선스는 각 항목에 기재했습니다. 팀 작성 코드에 대한 별도의 공개 라이선스는 이 준비 단계에서 임의로 부여하지 않았습니다.
