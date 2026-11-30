# 학습된 모델 배치

체크포인트 가중치는 이 코드·데이터 묶음에 포함하지 않았습니다. 발표에 사용한 체크포인트 폴더 전체를 아래처럼 배치하거나 `KOGPT2_MODEL_DIR`로 실제 폴더를 지정합니다.

```text
models/kogpt2_nsmc_model/
  config.json
  generation_config.json
  model.safetensors
  tokenizer.json
  tokenizer_config.json
```

제공 모델과 비교할 파일 크기·SHA-256은 `checkpoint_manifest.json`에 있습니다. 가중치 파일은 500,671,104바이트입니다. `python train_kogpt2.py`로 새 모델을 학습할 수도 있습니다. 새 학습은 난수와 환경에 따라 발표 모델과 다른 결과를 내며 기존 체크포인트의 전체 학습 이력을 재현한다고 보장하지 않습니다. 학습 시 같은 폴더에 모델을 저장하므로 기존 모델을 보존하려면 다른 `KOGPT2_MODEL_DIR`를 지정하세요.

기반 모델: [SKT-AI/KoGPT2](https://github.com/SKT-AI/KoGPT2), [skt/kogpt2-base-v2](https://huggingface.co/skt/kogpt2-base-v2). 원저장소의 라이선스는 CC BY-NC-SA 4.0이며 전문은 `licenses/KoGPT2-LICENSE.txt`에 포함했습니다.
