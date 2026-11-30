import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / 'data/ratings_train.txt'
SAVE_DIR = Path(os.environ.get('KOGPT2_MODEL_DIR', str(BASE_DIR / 'models/kogpt2_nsmc_model'))).expanduser().resolve()
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM
from torch.optim import AdamW

# 1. 모델 및 토크나이저 불러오기 (add_special_tokens 절대 호출 금지!)
MODEL_NAME = "skt/kogpt2-base-v2"
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    MODEL_NAME,
    bos_token='</s>',
    eos_token='</s>',
    unk_token='<unk>',
    pad_token='<pad>',
    mask_token='<mask>'
)

# 모델 로드 (resize_token_embeddings 불필요)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(f"사용 디바이스: {device}")

# 2. NSMC 데이터셋 클래스 정의
class NSMCDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_len=64, max_samples=30000):
        self.samples = []
        with open(file_path, 'r', encoding='utf-8') as f:
            next(f)  # 헤더 스킵
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                parts = line.strip().split('\t')
                if len(parts) != 3:
                    continue
                _, doc, label = parts
                doc = doc.strip()
                if not doc:
                    continue
                
                # 내장된 <unused0>, <unused1> 사용 (토크나이저 구조 보존)
                prefix = '<unused0>' if int(label) == 1 else '<unused1>'
                text = f"{prefix} {doc}{tokenizer.eos_token}"
                
                encodings = tokenizer(
                    text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_len,
                    padding='max_length',
                    return_tensors='pt'
                )
                
                input_ids = encodings['input_ids'].squeeze(0)
                attention_mask = encodings['attention_mask'].squeeze(0)
                
                labels = input_ids.clone()
                labels[attention_mask == 0] = -100
                
                self.samples.append((input_ids, attention_mask, labels))

        # 학습 시작 전 토크나이징이 정상인지 1개 샘플 검증 출력
        sample_ids = self.samples[0][0]
        valid_ids = sample_ids[sample_ids != tokenizer.pad_token_id]
        print(f"[검증] 첫 번째 학습 데이터 디코딩: {tokenizer.decode(valid_ids)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

# 3. 데이터로더 및 옵티마이저 설정
dataset = NSMCDataset(DATA_FILE, tokenizer, max_len=64, max_samples=30000)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

optimizer = AdamW(model.parameters(), lr=3e-5)
epochs = 2

# 4. 파인튜닝 학습 루프
model.train()
for epoch in range(epochs):
    total_loss = 0
    for step, (input_ids, attention_mask, labels) in enumerate(dataloader):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if (step + 1) % 200 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Step [{step+1}/{len(dataloader)}] Loss: {loss.item():.4f}")

    print(f"==> Epoch {epoch+1} 평균 Loss: {total_loss / len(dataloader):.4f}")

# 5. 학습된 모델 및 토크나이저 저장
save_dir = SAVE_DIR
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"모델 저장 완료: {save_dir}")