import os
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from model import TranslationTransformer
from tokenizer import BilingualTokenizer
from dataset import TranslationDataset, collate_fn

# 1. 基础配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. 训练分词器
dataset = load_dataset("iwslt2017", "iwslt2017-zh-en")

# 3. 创建数据加载器
train_zh = list(item['translation']['zh'] for item in dataset['train'])
train_en = list(item['translation']['en'] for item in dataset['train'])

valid_zh = list(item['translation']['zh'] for item in dataset['validation'])
valid_en = list(item['translation']['en'] for item in dataset['validation'])

if os.path.exists('bilingual_bpe.model'):
    tokenizer = BilingualTokenizer('bilingual_bpe.model')
    print("加载分词器模型: bilingual_bpe.model")
else:
    tokenizer = BilingualTokenizer()
    tokenizer.train(train_zh, train_en, vocab_size= 20000)
    print("训练分词器模型: bilingual_bpe.model")

train_dataset  = TranslationDataset(train_zh, train_en, tokenizer, max_length = 200)
train_loader  = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn,  num_workers=4)

valid_dataset  = TranslationDataset(valid_zh, valid_en, tokenizer, max_length = 200)
valid_loader  = torch.utils.data.DataLoader(valid_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn,  num_workers=4)

# 4. 创建模型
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

# 5. 训练设置
optimizer = optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=0.1)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.0002, steps_per_epoch=len(train_loader), epochs=100, pct_start=0.2)

# 6. 训练循环
epochs = 100
best_loss = float('inf')

if os.path.exists('best_model.pt'):
    model.load_state_dict(torch.load('best_model.pt')['model_state_dict'])
    print("加载预训练模型: best_model.pt")
else:
    print("未找到预训练模型，开始从头训练。")

scaler = torch.cuda.amp.GradScaler() 

for epoch in range(epochs):
    model.train()
    train_loss = 0
    
    for batch_idx, batch in enumerate(train_loader):
        src = batch['src_ids'].to(device)
        tgt = batch['tgt_ids'].to(device)
        labels = batch['labels'].to(device)
        
        # 创建padding mask
        src_padding_mask = batch['src_padding_mask'].to(device)
        tgt_padding_mask = batch['tgt_padding_mask'].to(device)
        
        optimizer.zero_grad()
        
        # 混合精度训练
        with torch.cuda.amp.autocast():
            outputs = model(src, tgt, src_padding_mask, tgt_padding_mask)
            loss = criterion(outputs.view(-1, tokenizer.vocab_size), labels.view(-1))
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update() 
        scheduler.step()
        
        train_loss += loss.item()
        
        # 每100个batch打印一次进度
        if batch_idx % 100 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
    
    avg_train_loss = train_loss / len(train_loader)
    
    # 验证
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in valid_loader:
            src = batch['src_ids'].to(device)
            tgt = batch['tgt_ids'].to(device)
            labels = batch['labels'].to(device)
            
            # 创建padding mask
            src_padding_mask = batch['src_padding_mask'].to(device)
            tgt_padding_mask = batch['tgt_padding_mask'].to(device)
            
            outputs = model(src, tgt, src_padding_mask, tgt_padding_mask)
            loss = criterion(
                outputs.view(-1, tokenizer.vocab_size),
                labels.view(-1)
            )
            val_loss += loss.item()
    
    avg_val_loss = val_loss / len(valid_loader)

    print(f"训练损失: {avg_train_loss:.4f}")
    print(f"验证损失: {avg_val_loss:.4f}")
    
    # 保存最佳模型
    if avg_val_loss < best_loss:
        best_loss = avg_val_loss
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_val_loss,
            'tokenizer_vocab_size': tokenizer.vocab_size,
        }, f'best_model.pt')
        print(f"保存最佳模型: best_model.pt (验证损失: {avg_val_loss:.4f})")
    
    # 每10轮保存一个检查点
    if (epoch + 1) % 10 == 0:
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_val_loss,
        }, f'checkpoint_epoch_{epoch+1}.pt')
        print(f"保存检查点: checkpoint_epoch_{epoch+1}.pt")