import torch
from torch.utils.data import Dataset
from typing import Dict, List
from datasets import load_dataset
from tokenizer import BilingualTokenizer

class TranslationDataset(Dataset):
    def __init__(self, zh_texts: List[str], en_texts: List[str], tokenizer, max_length):
        
        self.zh_texts = zh_texts
        self.en_texts = en_texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.zh_texts)
    
    def __getitem__(self, idx: int) -> Dict:
        zh_text = self.zh_texts[idx]
        en_text = self.en_texts[idx]
        
        src_ids = self.tokenizer.encode(zh_text, "zh", add_bos_eos=True)
        tgt_ids = self.tokenizer.encode(en_text, "en", add_bos_eos=True)
        
        src_ids = src_ids[:self.max_length]
        tgt_ids = tgt_ids[:self.max_length]
        
        labels = tgt_ids[1:]    # 目标序列的标签，去掉<bos>
        tgt_ids = tgt_ids[:-1]  # 去掉<eos> 

        return {
            'src_text': zh_text,
            'tgt_text': en_text,
            'src_ids': torch.tensor(src_ids, dtype=torch.long),
            'tgt_ids': torch.tensor(tgt_ids, dtype=torch.long),
            'labels': torch.tensor(labels, dtype=torch.long),
        }

def collate_fn(batch: List[Dict]) -> Dict:
    batch_size = len(batch)
    
    max_src_len = max(len(item['src_ids']) for item in batch)
    max_tgt_len = max(len(item['tgt_ids']) for item in batch)
    
    src_ids = torch.full((batch_size, max_src_len), 0, dtype=torch.long)
    tgt_ids = torch.full((batch_size, max_tgt_len), 0, dtype=torch.long)
    labels = torch.full((batch_size, max_tgt_len), 0, dtype=torch.long)
    
    src_padding_mask = torch.zeros(batch_size, max_src_len, dtype=torch.bool)
    tgt_padding_mask = torch.zeros(batch_size, max_tgt_len, dtype=torch.bool)
    
    src_texts = []
    tgt_texts = []
    
    for i, item in enumerate(batch):
        src_len = len(item['src_ids'])
        tgt_len = len(item['tgt_ids'])
        
        src_ids[i, :src_len] = item['src_ids']
        tgt_ids[i, :tgt_len] = item['tgt_ids']
        labels[i, :tgt_len] = item['labels']
        
        src_texts.append(item['src_text'])
        tgt_texts.append(item['tgt_text'])

        src_padding_mask[i, src_len:] = True
        tgt_padding_mask[i, tgt_len:] = True
    
    return {
        'src_ids': src_ids,
        'tgt_ids': tgt_ids,
        'labels': labels,
        'src_padding_mask': src_padding_mask,
        'tgt_padding_mask': tgt_padding_mask,
        'src_texts': src_texts,
        'tgt_texts': tgt_texts,
    }

if __name__ == "__main__":
    
    dataset = load_dataset("iwslt2017", "iwslt2017-zh-en")
    
    train_zh = list(item['translation']['zh'] for item in dataset['train'])
    train_en = list(item['translation']['en'] for item in dataset['train'])
    
    valid_zh = list(item['translation']['zh'] for item in dataset['validation'])
    valid_en = list(item['translation']['en'] for item in dataset['validation'])  
    
    tokenizer = BilingualTokenizer('bilingual_bpe.model')
    tokenizer.train(train_zh, train_en, vocab_size=20000)
    
    train_dataset  = TranslationDataset(train_zh, train_en, tokenizer, max_length = 200)
    train_loader  = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn,  num_workers=4)

    valid_dataset  = TranslationDataset(valid_zh, valid_en, tokenizer, max_length = 200)
    valid_loader  = torch.utils.data.DataLoader(valid_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn,  num_workers=4)
    
    batch = next(iter(train_loader))
    print(f"\n批处理形状:")
    print(f"src_ids: {batch['src_ids'].shape}")
    print(f"tgt_ids: {batch['tgt_ids'].shape}")
    print(f"labels: {batch['labels'].shape}")
    
    print(f"\n第一个样本:")
    print(f"中文: {batch['src_texts'][0]}")
    print(f"英文: {batch['tgt_texts'][0]}")