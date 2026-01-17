from datasets import load_dataset
import sentencepiece as spm
from typing import List
import os

class BilingualTokenizer:
    def __init__(self, model_path: str = None):
        self.sp = None
        if model_path and os.path.exists(model_path):
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(model_path)
    
    def train(self, zh_corpus: List[str], en_corpus: List[str], 
              vocab_size: int = 20000, model_prefix: str = "bilingual_bpe"):
        
        corpus = []
        for text in zh_corpus:
            corpus.append(f"[ZH]{text}")
        for text in en_corpus:
            corpus.append(f"[EN]{text}")
        
        corpus_path = f"{model_prefix}_corpus.txt"
        with open(corpus_path, "w", encoding="utf-8") as f:
            for text in corpus:
                f.write(text + "\n")
        
        spm.SentencePieceTrainer.train(
            input=corpus_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            character_coverage=0.9999,
            model_type="bpe",
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            user_defined_symbols=['[ZH]', '[EN]']
            )
        
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(f"{model_prefix}.model")
        
        print(f"训练完成！词汇表大小: {self.get_vocab_size()}")
        os.remove(corpus_path)
        os.remove(f"{model_prefix}.vocab")
    
    def encode(self, text: str, lang: str = "zh", add_bos_eos: bool = True) -> List[int]:
        
        lang_id = self.sp.PieceToId(f"[{lang.upper()}]")
        token_ids = self.sp.encode(text, out_type=int)
        
        if add_bos_eos:
            token_ids = [self.bos_id, lang_id] + token_ids + [self.eos_id]
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        
        special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id}
        token_ids = [tid for tid in token_ids if tid not in special_ids]
        
        text = self.sp.decode(token_ids)
        text = text.replace("[ZH]", "").replace("[EN]", "").strip()
        return text
    
    
    def tokenize_with_details(self, text: str, lang: str = "zh"):
        print(f"\n{'='*50}")
        print(f"分词详情 - {'中文' if lang == 'zh' else '英文'}")
        print(f"原始文本: {text}")
        
        lang_tag = f"[{lang.upper()}]"
        lang_id = self.sp.PieceToId(lang_tag)
        print(f"语言标记 '{lang_tag}' 的 ID: {lang_id}")
        
        pieces = self.sp.encode_as_pieces(text)
        token_ids = self.sp.encode(text, out_type=int)
        print(f"原始文本 BPE 分词: {pieces}")
        print(f"原始文本 Token IDs: {token_ids}")
        
        full_ids = [self.bos_id, lang_id] + token_ids + [self.eos_id]
        print(f"最终输入序列: {full_ids}")
        
        return pieces, full_ids
    
    def get_vocab_size(self) -> int: 
        return self.sp.get_piece_size() if self.sp else 0
    
    @property
    def vocab_size(self) -> int: return self.sp.get_piece_size() if self.sp else 0
    @property
    def pad_id(self) -> int: return 0
    @property
    def unk_id(self) -> int: return 1
    @property
    def bos_id(self) -> int: return 2
    @property
    def eos_id(self) -> int: return 3


if __name__ == "__main__":

    dataset = load_dataset("iwslt2017", "iwslt2017-zh-en")
    zh_corpus = list(item['translation']['zh'] for item in dataset['train'])
    en_corpus = list(item['translation']['en'] for item in dataset['train'])
    
    tokenizer = BilingualTokenizer()
    tokenizer.train(zh_corpus, en_corpus, vocab_size=20000)
    
    print(f"\n词汇表大小: {tokenizer.vocab_size}")
    
    test_zh = "今天天气很好"
    test_en = "The weather is nice"
    
    zh_pieces, zh_ids = tokenizer.tokenize_with_details(test_zh, "zh")
    print(f"解码: {tokenizer.decode(zh_ids)}")
    
    en_pieces, en_ids = tokenizer.tokenize_with_details(test_en, "en")
    print(f"解码: {tokenizer.decode(en_ids)}")