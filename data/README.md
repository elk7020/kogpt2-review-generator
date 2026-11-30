# NSMC 데이터

출처: [e9t/nsmc — Naver sentiment movie corpus](https://github.com/e9t/nsmc)

원저장소가 표시하는 데이터 라이선스는 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)입니다. 출처와 라이선스 표기를 보존합니다.

| 파일 | 원본 행 수 | 용도 |
| --- | ---: | --- |
| ratings_train.txt | 150,000 | 제공 학습 코드가 앞 30,000행만 읽음 |
| ratings_test.txt | 50,000 | 학습과 분리한 추가 평가 |

탭으로 구분한 `id`, `document`, `label` 열입니다. `1`은 긍정, `0`은 부정이며 개별 1~5점 별점은 포함하지 않습니다. 제공 학습 파일과 평가에 사용한 공식 테스트 파일을 내용 수정 없이 포함했습니다. SHA-256과 파일 크기는 `manifest.json`에 기록했습니다. 빈 리뷰 등은 코드가 로딩 과정에서 제외합니다.
