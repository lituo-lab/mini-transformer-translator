import torch
import torch.nn as nn
import math

# 1. 多头注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1):
        super().__init__()
        assert d_model % n_head == 0, "d_model 必须能被 n_head 整除"
        
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_model // n_head
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        
        self.fc_out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        
        batch_size = query.shape[0]

        # 线性变换 + 分头 [batch, n_head, seq_len, d_k]
        Q = self.w_q(query).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        
        # 缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 应用掩码 (mask 为 True 的地方填充负无穷)
        if mask is not None:
            scores = scores.masked_fill(mask == True, -1e4)
        
        attention = torch.softmax(scores, dim=-1)
        out = torch.matmul(self.dropout(attention), V)

        # 拼接头部
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.fc_out(out)

# 2. 前馈神经网络
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, dim_feedforward, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
    
    def forward(self, x):
        return self.net(x)

# 3. 位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# 4. 编码器层与解码器层
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_head, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout)
        self.ffn = PositionwiseFeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_head, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_head, dropout)
        self.ffn = PositionwiseFeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, enc_output, enc_output, src_mask)))
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x

# 5. 完整的 Transformer 类
class TranslationTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, n_head=8, 
                 num_encoder_layers=4, num_decoder_layers=6, 
                 dim_feedforward=1024, dropout=0.1, max_len=200):
        super().__init__()
        
        self.d_model = d_model
        
        # 嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # 编码器与解码器堆叠
        self.encoder_layers = nn.ModuleList([ EncoderLayer(d_model, n_head, dim_feedforward, dropout) for _ in range(num_encoder_layers) ])
        self.decoder_layers = nn.ModuleList([ DecoderLayer(d_model, n_head, dim_feedforward, dropout) for _ in range(num_decoder_layers) ])
        
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        
        # 初始化
        for p in self.parameters():
            if p.dim() > 1: nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_padding_mask=None, tgt_padding_mask=None):
        # 1. 生成 4D Mask
        # src_padding_mask 形状: [batch, src_len] -> [batch, 1, 1, src_len]
        s_mask = None
        if src_padding_mask is not None:
            s_mask = src_padding_mask.bool().unsqueeze(1).unsqueeze(2)

        # tgt_mask = 因果掩码 + Padding掩码
        t_seq_len = tgt.size(1)
        # 因果掩码 [t_seq_len, t_seq_len]
        look_ahead_mask = torch.triu(torch.ones((t_seq_len, t_seq_len), device=tgt.device), 1).bool()
        if tgt_padding_mask is not None:
            t_mask = tgt_padding_mask.bool().unsqueeze(1).unsqueeze(2) | look_ahead_mask
        else:
            t_mask = look_ahead_mask

        # 2. 前向传播
        src_emb = self.pos_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        
        enc_out = src_emb
        for layer in self.encoder_layers:
            enc_out = layer(enc_out, s_mask)
            
        dec_out = tgt_emb
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out, s_mask, t_mask)
            
        return self.output_layer(dec_out)


if __name__ == "__main__":
    # 1. 模拟超参数
    src_vocab = 1000  # 源语言词汇表大小
    tgt_vocab = 2000  # 目标语言词汇表大小
    batch_size = 2
    src_len = 5
    tgt_len = 6
    d_model = 256
    pad_idx = 0  # 假设 0 是 padding id

    # 2. 实例化模型
    model = TranslationTransformer(
        src_vocab_size=src_vocab, 
        tgt_vocab_size=tgt_vocab,
        d_model=d_model,
        n_head=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        max_len=100
    )
    model.eval()

    # 3. 构造模拟数据
    # Batch 中第一个样本长度正常，第二个样本末尾补 0 (Padding)
    src_data = torch.tensor([
        [1, 2, 3, 4, 5],      # 样本 1
        [1, 2, 3, 0, 0]       # 样本 2 (后两个是 padding)
    ], dtype=torch.long)

    tgt_data = torch.tensor([
        [1, 2, 3, 4, 5, 6],   # 样本 1
        [1, 2, 0, 0, 0, 0]    # 样本 2 (后四个是 padding)
    ], dtype=torch.long)

    # 4. 构造 Padding Mask (与训练循环中的逻辑一致)
    src_padding_mask = (src_data == pad_idx)
    tgt_padding_mask = (tgt_data == pad_idx)

    print(f"--- 模型测试 ---")
    print(f"输入 Batch 大小: {batch_size}")
    print(f"源序列形状: {src_data.shape}, 目标序列形状: {tgt_data.shape}")
    print(f"源 Padding Mask 形状: {src_padding_mask.shape}")

    # 5. 前向传播
    with torch.no_grad():
        output = model(
            src_data, 
            tgt_data, 
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt_padding_mask
        )
    
    # 6. 维度校验
    expected_shape = (batch_size, tgt_len, tgt_vocab)
    print(f"期望输出形状: {expected_shape}")
    print(f"输出张量形状: {output.shape}")
    assert output.shape == expected_shape, "输出形状与预期不符！"
    
    # 7. 检查模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params / 1e6:.2f} M")