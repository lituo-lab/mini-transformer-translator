import torch
from model import TranslationTransformer
from tokenizer import BilingualTokenizer

input_text = "当我读那本书时，我深受启发，并且决定改变自己的生活方式。"
input_text = "我在一家科技公司工作，在下班后我经常会去健身和游泳。"
input_text = "任何复杂的事物，本质上都是简单事物的组合。"

print("=" * 20 + " 翻译开始 " + "=" * 20)

# 1. 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. 加载分词器
tokenizer_path = "bilingual_bpe.model"
tokenizer = BilingualTokenizer(tokenizer_path)

# 3. 加载模型权重
model_path = "best_model.pt"
checkpoint = torch.load(model_path, map_location=device)

vocab_size = checkpoint.get('tokenizer_vocab_size', tokenizer.vocab_size)
print(f"0. 加载模型权重: {model_path}，词汇表大小: {vocab_size}")

# 4. 创建模型（必须和训练时完全一致）
model = TranslationTransformer(
    src_vocab_size=tokenizer.vocab_size,
    tgt_vocab_size=tokenizer.vocab_size,
    d_model=256,
    n_head=8,
    num_encoder_layers = 4,
    num_decoder_layers = 4,
    dim_feedforward=1024,
    dropout=0.1,
    max_len=200).to(device)

# 5. 加载权重
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 6. 编码源语言
print("\n1. 输入中文句子:")
print(f"   中文句子: {input_text}")

print("\n2. 编码中文句子:")
src_tokens = tokenizer.encode(input_text, "zh", add_bos_eos=True)
print(f"   Token IDs: {src_tokens}")

src_tensor = torch.tensor([src_tokens], device=device)
print(f"   张量形状: {src_tensor.shape}")

# 7. 生成翻译
print("\n3. 生成英文翻译:")

with torch.no_grad():
    # 贪婪解码
    max_length = 200
    tgt_tokens = [tokenizer.bos_id, tokenizer.sp.PieceToId("[EN]")] 

    for step in range(max_length):
        tgt_tensor = torch.tensor([tgt_tokens], device=device)
        
        # 创建padding mask
        src_padding_mask = (src_tensor == tokenizer.pad_id).to(device)
        tgt_padding_mask = (tgt_tensor == tokenizer.pad_id).to(device)                   
        # 前向传播
        output = model(src_tensor, tgt_tensor, 
                        src_padding_mask=src_padding_mask,
                        tgt_padding_mask=tgt_padding_mask)    
        
        # 获取最后一个token的预测
        next_token_logits = output[0, -1, :]
        next_token_id = torch.argmax(next_token_logits).item()
        
        # 显示进度
        current_text = tokenizer.decode(tgt_tokens[1:])
        print(f"   第{step+1:2d}步: '{current_text}' -> '{tokenizer.decode([next_token_id])}'")
        
        # 停止条件
        if next_token_id == tokenizer.eos_id: print("   ✓ 生成结束"); break
        tgt_tokens.append(next_token_id)

# 8. 最终结果
print("\n4. 最终翻译结果:")
final_tokens = tgt_tokens[1:-1]  # 去掉<bos>和<eos>
final_text = tokenizer.decode(final_tokens)
print(f"   最终token IDs: {final_tokens}")
print(f"   翻译结果: {final_text}")