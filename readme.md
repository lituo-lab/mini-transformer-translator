# Transformer中英翻译项目

一个基于Transformer架构的端到端中英机器翻译系统，使用HuggingFace的IWSLT2017数据集进行训练。

## 📁 项目结构

```
.
├── tokenizer.py       # 双语BPE分词器
├── dataset.py         # 数据加载和预处理
├── model.py           # Transformer模型定义
├── train.py           # 模型训练脚本
├── translation.py     # 推理/翻译脚本
├── bilingual_bpe.model  # 分词器模型
└── best_model.pt        # 最佳模型权重
```

## ✨ 功能特性

- **双语分词器**：支持中英文的BPE分词，自动添加语言标记
- **完整Transformer**：手写标准的Encoder-Decoder架构
- **端到端训练**：从数据预处理到模型训练的全流程
- **交互式翻译**：支持实时中文到英文的翻译

## 📋 环境要求

### 已验证的兼容环境

```bash
# 核心依赖版本（经测试稳定）
操作系统: Linux 6.8.0-85-generic   # 或 Windows/macOS
Python 版本: 3.10+                 # 推荐3.10-3.11
PyTorch 版本: 2.3.0+cu121          # CUDA 12.1版本
CUDA 工具包: 12.1                  # 如需GPU训练
```

### 完整的依赖库版本

```python
# requirements.txt
torch==2.3.0+cu121           # PyTorch深度学习框架
datasets==3.6.0              # HuggingFace数据集库
sentencepiece==0.2.1         # BPE分词器实现
transformers==4.55.2         # HuggingFace模型库（可选依赖）
numpy>=1.24.0                # 数值计算
tqdm>=4.65.0                 # 进度条显示
``` 


## 🚀 快速开始

### 1. 安装依赖

```bash
pip install torch datasets sentencepiece
```

### 2. 训练模型

```bash
python train.py
```

### 3. 使用训练好的模型翻译

```bash
python translation.py
```

## 🔧 核心模块

### 分词器 (`tokenizer.py`)
- 基于SentencePiece的BPE分词
- 支持语言标记 `[ZH]` 和 `[EN]`
- 词汇表大小：4000

### 数据集 (`dataset.py`)
- 动态padding和masking
- 支持批处理
- Teacher forcing训练

### Transformer模型 (`model.py`)
- 可配置的Encoder/Decoder层数
- 位置编码
- Multi-Head Attention

## ⚙️ 配置参数

```python
# 模型配置
d_model = 256           # 嵌入维度
nhead = 8               # 注意力头数
num_encoder_layers = 4  # Encoder层数
num_decoder_layers = 4  # Decoder层数
dim_feedforward = 1024  # 前馈网络维度
dropout = 0.1           # Dropout率

# 训练配置
batch_size = 64         # 批处理大小
learning_rate = 1e-4    # 学习率
max_length = 200        # 最大序列长度
```

## 📊 数据集

使用 **IWSLT2017 zh-en** 数据集：
- 训练集：~200k 中英平行句对
- 验证集：~1k 句对
- 自动从HuggingFace下载


## 📈 训练过程

1. **分词器训练**：在训练集上训练BPE分词器
2. **模型训练**：使用交叉熵损失进行监督训练
3. **验证评估**：每轮在验证集上计算损失
4. **模型保存**：保存最佳模型和检查点

## 🛠️ 自定义训练

修改 `train.py` 中的参数：
- 调整模型大小
- 修改训练轮数
- 更改批处理大小
- 调整学习率等超参数

## 📝 注意事项

1. 首次运行会自动下载数据集（约200MB）
2. 训练需要GPU以获得较好性能
3. 默认配置下训练时间较长（建议使用GPU）
4. 模型保存为PyTorch格式，可跨平台使用

## 🤝 贡献

欢迎提交Issue和Pull Request来改进项目！

## 📄 许可证

MIT License