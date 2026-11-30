import os
import re
import random
import torch
from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM

# 스크립트 위치 기준으로 작업 디렉토리 고정 및 모델 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
SAVE_DIR = os.path.abspath(os.path.expanduser(os.environ.get('KOGPT2_MODEL_DIR', os.path.join(BASE_DIR, 'models', 'kogpt2_nsmc_model'))))

if not os.path.exists(SAVE_DIR):
    raise FileNotFoundError(f"모델 폴더를 찾을 수 없습니다: '{SAVE_DIR}'")

tokenizer = PreTrainedTokenizerFast.from_pretrained(
    SAVE_DIR,
    bos_token='</s>',
    eos_token='</s>',
    unk_token='<unk>',
    pad_token='<pad>',
    mask_token='<mask>',
    local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(SAVE_DIR, local_files_only=True)
model.config.pad_token_id = tokenizer.pad_token_id
model.config.eos_token_id = tokenizer.eos_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id
model.generation_config.eos_token_id = tokenizer.eos_token_id

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

# 시작 문구 11개 중 7개는 빈 문자열(약 63.6%), 4개는 키워드 문구
POS_STARTERS = ['', '', '', '', '', '', '', '재밌어요 ', '시간 가는줄 모르고 ', '기대 이상으로 ', '오랜만에 나온 명작']
NEG_STARTERS = ['', '', '', '', '', '', '', '기대 이하 ', '돈 아깝다 ', '지루하다 ', '쓰레기 ']

def is_valid_review(text):
    # 완성형 한글이 최소 2글자 이상 포함되어야 함 (ㅋㅋㅋ, ... 등 순수 노이즈 제거)
    hangul_chars = re.findall(r'[가-힣]', text)
    if len(hangul_chars) < 2:
        return False
    # 자음/모음 단독 반복 비율이 너무 높은 경우 제외
    jamo_chars = re.findall(r'[ㄱ-ㅎㅏ-ㅣ]', text)
    if len(jamo_chars) > len(hangul_chars) * 0.6:
        return False
    return True

def generate_review(sentiment, num_samples=5):
    base_prefix = '<unused0> ' if sentiment == 1 else '<unused1> '
    starters = POS_STARTERS if sentiment == 1 else NEG_STARTERS
    
    reviews = []
    attempts = 0
    
    while len(reviews) < num_samples and attempts < 5:
        attempts += 1
        starter = random.choice(starters)
        prompt = base_prefix + starter
        
        encoded = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=encoded['input_ids'],
                attention_mask=encoded['attention_mask'],
                max_new_tokens=50,
                min_new_tokens=5,           # 짧은 구어체와 긴 서술형이 자연스럽게 섞이도록 허용
                do_sample=True,
                top_k=0,
                top_p=0.92,
                temperature=0.88,           # 문맥 자연스러움과 다양성의 균형점
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                num_return_sequences=num_samples * 2
            )

        for output in outputs:
            text = tokenizer.decode(output, skip_special_tokens=True)
            text = text.replace('\ufffd', '').strip()
            text = text.replace(' 미 ', '').strip()
            
            if is_valid_review(text) and text not in reviews:
                reviews.append(text)
                if len(reviews) == num_samples:
                    break
                    
    return reviews

if __name__ == '__main__':
    print(f"로드된 모델 경로: {SAVE_DIR} (Device: {device})")
    while True:
        user_input = input('\n감정 조건 입력 (1: 긍정, 0: 부정, q: 종료): ').strip()
        if user_input == 'q':
            break
        if user_input not in ['0', '1']:
            print('0 또는 1만 입력.')
            continue

        sentiment = int(user_input)
        label_str = '긍정(1)' if sentiment == 1 else '부정(0)'
        print(f'\n[{label_str} 랜덤 리뷰 생성 결과]')
        
        results = generate_review(sentiment, num_samples=5)
        for i, rev in enumerate(results, 1):
            print(f"{i}. {rev}")