"""Reproducible evaluation of the supplied local KoGPT2 checkpoint (no training)."""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
import csv
from datetime import date
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import time
import urllib.request
from collections import Counter
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/latest'
OUT.mkdir(parents=True, exist_ok=True)
WORK = ROOT / 'data'
TRAIN = ROOT / 'data/ratings_train.txt'
SOURCE = 'https://raw.githubusercontent.com/e9t/nsmc/master/ratings_test.txt'
torch.set_num_threads(4)
spec = importlib.util.spec_from_file_location('supplied_generator', ROOT / 'generate_kogpt2.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
g.POS_STARTERS = ['']
g.NEG_STARTERS = ['']

print('Generation: empty starters, otherwise supplied generator and post-filter unchanged.', flush=True)
random.seed(999); torch.manual_seed(999)
g.generate_review(1, 1)  # Warm-up excluded from measurements.
records, batches = [], []
for run in range(10):
    for sentiment in (1, 0):
        seed = 1000 + run
        random.seed(seed); torch.manual_seed(seed)
        start = time.perf_counter()
        texts = g.generate_review(sentiment, 5)
        elapsed = time.perf_counter() - start
        batches.append({'run': run+1, 'sentiment': sentiment, 'seed': seed, 'count': len(texts), 'seconds': elapsed})
        for text in texts:
            records.append({'sample_id': f'S{len(records)+1:03d}', 'condition': sentiment, 'seed': seed, 'text': text})
        print(f'Generated run={run+1} sentiment={sentiment} count={len(texts)} seconds={elapsed:.3f}', flush=True)

rng = random.Random(20261129)
shuffled = records.copy(); rng.shuffle(shuffled)
for i, row in enumerate(shuffled, 1):
    row['blind_id'] = f'B{i:03d}'
(OUT / 'generated_samples.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
(OUT / 'blind_reviews.txt').write_text('\n'.join(f"{r['blind_id']}\t{r['text']}" for r in shuffled), encoding='utf-8')
(OUT / 'generation_batches.json').write_text(json.dumps(batches, indent=2), encoding='utf-8')
print('GENERATION_SAVED', flush=True)

test_path = WORK / 'ratings_test.txt'
if not test_path.exists():
    urllib.request.urlretrieve(SOURCE, test_path)
def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [r for r in csv.DictReader(f, delimiter='\t') if r.get('document','').strip() and r.get('label') in ('0','1')]
training_texts = {r['document'].strip() for r in read_rows(TRAIN)}
seen = set()
groups = {0: [], 1: []}
excluded = 0
for row in read_rows(test_path):
    text = row['document'].strip()
    if text in training_texts or text in seen:
        excluded += 1
        continue
    seen.add(text)
    groups[int(row['label'])].append(row)
rng = random.Random(20261129)
selected = rng.sample(groups[0], 200) + rng.sample(groups[1], 200)
rng.shuffle(selected)
for row in selected:
    row['label'] = int(row['label'])
    row['document'] = row['document'].strip()
(OUT / 'heldout_reviews.json').write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding='utf-8')

@torch.inference_mode()
def score(rows, flipped=False):
    inputs = []
    for row in rows:
        sentiment = 1-row['label'] if flipped else row['label']
        prefix = '<unused0>' if sentiment == 1 else '<unused1>'
        inputs.append(f"{prefix} {row['document']}{g.tokenizer.eos_token}")
    enc = g.tokenizer(inputs, add_special_tokens=False, padding='max_length', truncation=True,
                      max_length=64, return_tensors='pt').to(g.device)
    logits = g.model(**enc, use_cache=False).logits[:, :-1, :].contiguous()
    labels = enc['input_ids'][:, 1:].clone()
    labels[enc['attention_mask'][:, 1:] == 0] = -100
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                             ignore_index=-100, reduction='none').reshape(labels.shape)
    return losses.sum(1).cpu().tolist(), (labels != -100).sum(1).cpu().tolist()

scored = []
for start in range(0, len(selected), 8):
    rows = selected[start:start+8]
    correct, counts = score(rows)
    flipped, flipped_counts = score(rows, True)
    assert counts == flipped_counts
    for row, nll, wrong, count in zip(rows, correct, flipped, counts):
        scored.append({'id':row['id'], 'label':row['label'], 'tokens':count,
                       'correct_nll_sum':nll, 'flipped_nll_sum':wrong})
    if (start+8) % 80 == 0:
        print(f'Heldout scoring: {start+8}/400', flush=True)

def aggregate(rows):
    tokens = sum(r['tokens'] for r in rows)
    loss = sum(r['correct_nll_sum'] for r in rows)/tokens
    flip = sum(r['flipped_nll_sum'] for r in rows)/tokens
    return {'reviews':len(rows),'scored_tokens':tokens,'loss_nats_per_token':loss,'perplexity':math.exp(loss),
            'flipped_loss':flip,'flipped_perplexity':math.exp(flip),
            'correct_condition_preferred':sum(r['correct_nll_sum'] < r['flipped_nll_sum'] for r in rows)}
timings = [r['seconds'] for r in batches]
summary = {
    'date':date.today().isoformat(),'device':str(g.device),'cpu_threads':torch.get_num_threads(),
    'generation':{'samples':len(records),'per_condition':dict(Counter(r['condition'] for r in records)),
        'starter':'empty', 'seeds':list(range(1000,1010)), 'batches':len(batches),'samples_per_batch':5,
        'seconds_mean':statistics.mean(timings),'seconds_median':statistics.median(timings),
        'seconds_min':min(timings),'seconds_max':max(timings),
        'exact_duplicate_extra_count':len(records)-len({r['text'] for r in records}),
        'exact_training_match_count':sum(r['text'] in training_texts for r in records)},
    'heldout':{'source':SOURCE,'file_sha256':hashlib.sha256(test_path.read_bytes()).hexdigest(),
        'sample_seed':20261129,'max_tokens':64,'selection':'200 per label, remove exact text matches to full training file and test duplicates',
        'excluded_overlap_or_duplicate':excluded,'all':aggregate(scored),
        'negative':aggregate([r for r in scored if r['label']==0]),
        'positive':aggregate([r for r in scored if r['label']==1])},
    'limitations':['Single checkpoint; no pre-finetuning baseline evaluated.',
        'Generated samples include the supplied generator post-filter.',
        'Heldout membership follows supplied training code; complete checkpoint training history is unavailable.',
        'Perplexity is computed on prefixes of reviews truncated to 64 tokens, excluding pad and initial condition token.',
        'Exact text match checks do not detect near-copying.'],
}
(OUT / 'heldout_scores.json').write_text(json.dumps(scored,indent=2),encoding='utf-8')
(OUT / 'objective_results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
