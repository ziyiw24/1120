# Mol-BERT Embedding 使用说明

## 概述

`stage1_molbert_embedding.py` 脚本使用 Mol-BERT（基于 BERT 的分子表示学习模型）来生成分子 embedding。

## 当前状态

⚠️ **注意**：由于 HuggingFace 模型加载时可能出现段错误（segmentation fault），脚本已内置备用方案。

### 问题说明

某些 HuggingFace 预训练模型（如 `seyonec/ChemBERTa-zinc-base-v1`）在加载时可能出现段错误，这通常是由于：
- 模型与当前环境不兼容
- Tokenizer 配置问题
- 内存不足

### 解决方案

#### 方案1：使用备用方法（推荐，当前默认）

脚本会自动检测模型加载失败，并使用 Morgan 指纹作为备用方法：

```bash
cd scripts
python3 stage1_molbert_embedding.py
```

或者显式使用备用方法：

```bash
cd scripts
USE_MORGAN_FALLBACK=1 python3 stage1_molbert_embedding.py
```

#### 方案2：尝试其他模型

如果遇到段错误，可以修改脚本中的模型列表，尝试其他模型：

```python
huggingface_models = [
    'DeepChem/ChemBERTa-77M-MLM',      # 较小的模型
    # 其他模型...
]
```

#### 方案3：使用官方 molbert 库

如果需要使用真正的 Mol-BERT，可以：

1. 安装官方库：
```bash
pip install molbert
```

2. 下载预训练模型（从 GitHub: https://github.com/EBjerrum/molbert）

3. 修改脚本使用官方库方法

#### 方案4：使用 conda 环境

段错误可能是由于 Python 环境问题。尝试使用 conda 创建新环境：

```bash
conda create -n molbert python=3.9
conda activate molbert
pip install transformers torch tqdm
cd scripts
python3 stage1_molbert_embedding.py
```

## 输出文件

脚本会在 `results/molbert/` 目录下生成：

- `X_molbert_embeddings.npy` - 提取的 embedding 矩阵
- `molbert_embedding_results.png` - 可视化结果图
- `molbert_results_summary.json` - 结果摘要（JSON格式）

## 性能对比

当前使用备用方法（Morgan 指纹）的结果：
- **AUC**: 0.4936 ± 0.1704 (25折交叉验证)
- **Accuracy**: 0.4982 ± 0.1426

与之前方法对比：
- 原始Morgan FP: AUC = 0.5000
- RandomForest (原始特征): AUC = 0.6245
- D-MPNN Embedding: AUC = 0.6813
- **Mol-BERT Embedding (备用)**: AUC = 0.4936

## 未来改进

1. **使用真正的 Mol-BERT 模型**：解决段错误问题后，使用预训练的 Mol-BERT 模型
2. **尝试其他 SMILES BERT 模型**：如 ChemBERTa、MolBERT 等
3. **微调模型**：在您的数据集上微调预训练模型
4. **集成多种 embedding**：结合 Mol-BERT 和其他 embedding 方法

## 依赖要求

```bash
pip install transformers>=4.20.0 torch>=1.12.0 tqdm>=4.64.0
```

其他依赖见 `requirements.txt`

## 故障排除

### 问题1：段错误（Segmentation fault）

**症状**：脚本在加载模型时崩溃

**解决方案**：
- 使用备用方法：`USE_MORGAN_FALLBACK=1 python3 stage1_molbert_embedding.py`
- 检查 Python 和 transformers 版本
- 尝试使用 conda 环境

### 问题2：内存不足

**症状**：Out of memory 错误

**解决方案**：
- 减小 batch_size（脚本中已设置为 4）
- 减小 max_length（脚本中已设置为 128）
- 使用 CPU 而不是 GPU

### 问题3：模型下载失败

**症状**：无法从 HuggingFace 下载模型

**解决方案**：
- 检查网络连接
- 使用镜像站点
- 手动下载模型到本地

## 参考资源

- Mol-BERT GitHub: https://github.com/EBjerrum/molbert
- HuggingFace Transformers: https://huggingface.co/docs/transformers
- ChemBERTa: https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1

