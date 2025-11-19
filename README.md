# 植物源酚醛类LNP - AI预测项目

## 📁 项目结构

```
11xiangmu/
├── data/                          # 原始数据
│   └── 植物源酚醛类LNP.xlsx      # 原始Excel数据（48条样本）
│
├── scripts/                       # Python脚本
│   ├── stage1_baseline_model.py          # 阶段1：Baseline模型（Morgan FP）
│   ├── stage1_optimization.py            # 阶段1：特征选择优化
│   ├── stage1_advanced_optimization.py    # 阶段1：高级优化（多模型对比）
│   ├── stage1_chemprop_embedding.py       # Chemprop embedding（备用）
│   └── stage1_dmpnn_embedding.py           # D-MPNN风格embedding（推荐）
│
├── results/                       # 结果文件
│   ├── baseline/                  # Baseline模型结果
│   │   ├── X_features.npy        # 特征矩阵（Morgan FP + RDKit）
│   │   ├── y_labels.npy          # 标签
│   │   ├── shap_values.npy       # SHAP值
│   │   ├── task1_label_distribution.png
│   │   ├── task3_model_results.png
│   │   ├── task4_shap_analysis.png
│   │   └── task4_shap_summary.png
│   │
│   ├── optimization/              # 优化方法结果
│   │   ├── X_features_selected.npy
│   │   ├── selected_feature_indices.npy
│   │   ├── optimization_feature_analysis.png
│   │   ├── optimization_results.png
│   │   └── optimization_results_summary.csv
│   │
│   └── dmpnn/                     # D-MPNN embedding结果
│       ├── X_dmpnn_embeddings.npy
│       └── dmpnn_embedding_results.png
│
├── docs/                          # 文档
│   ├── README.md                  # 本文件
│   ├── QUICKSTART.md              # 快速开始指南
│   ├── STAGE1_README.md           # 阶段1详细说明
│   ├── OPTIMIZATION_REPORT.md     # 优化报告
│   └── DMPNN_EMBEDDING_REPORT.md  # D-MPNN方法报告
│
├── models/                        # 保存的模型（如有）
│
└── requirements.txt               # Python依赖包

```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

**注意**：如果`rdkit-pypi`安装失败，使用：
```bash
conda install -c conda-forge rdkit
```

如果`lightgbm`安装失败，需要先安装`libomp`：
```bash
brew install libomp  # macOS
```

### 2. 运行阶段1任务

#### 方法1：Baseline模型（Morgan FP）
```bash
cd scripts
python stage1_baseline_model.py
```

#### 方法2：D-MPNN Embedding（推荐）
```bash
cd scripts
python stage1_dmpnn_embedding.py
```

#### 方法3：特征选择优化
```bash
cd scripts
python stage1_optimization.py
```

#### 方法4：高级优化（多模型对比）
```bash
cd scripts
python stage1_advanced_optimization.py
```

---

## 📊 项目概述

### 目标
通过AI预测植物源酚醛类LNP分子的体内转染效率（TE），用于筛选更好的分子结构。

### 数据
- **样本数量**：48条
- **特征**：SMILES分子结构
- **标签**：Label_1（二分类：高/低TE）

### 阶段1任务
建立"分子结构 → TE高/低（二分类）"的baseline模型，验证任务可学性。

---

## 🎯 方法对比

| 方法 | AUC | 说明 |
|------|-----|------|
| 原始Morgan FP | 0.5000 | Baseline（随机水平） |
| RandomForest (原始特征) | 0.6245 | 特征选择优化后 |
| **D-MPNN Embedding** | **0.6813** | **推荐方法** |

### 最佳方法
**D-MPNN Embedding + RandomForest**
- AUC: 0.6813 ± 0.0824
- 相对提升: +36.3%（相比原始方法）

---

## 📖 详细文档

- **[QUICKSTART.md](docs/QUICKSTART.md)** - 快速开始指南
- **[STAGE1_README.md](docs/STAGE1_README.md)** - 阶段1详细说明
- **[OPTIMIZATION_REPORT.md](docs/OPTIMIZATION_REPORT.md)** - 优化方法报告
- **[DMPNN_EMBEDDING_REPORT.md](docs/DMPNN_EMBEDDING_REPORT.md)** - D-MPNN方法详细报告

---

## 🔧 脚本说明

### stage1_baseline_model.py
- **功能**：使用Morgan FP + RDKit descriptors建立baseline模型
- **输出**：`results/baseline/`目录下的所有文件

### stage1_optimization.py
- **功能**：基于SHAP和特征选择优化模型
- **输出**：`results/optimization/`目录下的文件

### stage1_advanced_optimization.py
- **功能**：测试多种模型和特征工程方法
- **输出**：`results/optimization/`目录下的对比结果

### stage1_dmpnn_embedding.py ⭐推荐
- **功能**：使用D-MPNN思路生成分子embedding
- **输出**：`results/dmpnn/`目录下的文件
- **优势**：性能最佳（AUC = 0.6813）

---

## 📈 结果解读

### 成功标准
- **AUC > 0.7**：任务可学，可进入下一阶段
- **AUC > 0.8**：非常不错
- **AUC > 0.85**：优秀

### 当前状态
- **最佳AUC**: 0.6813（接近可学阈值）
- **建议**：可以进入下一阶段，或继续优化

---

## 🛠️ 技术栈

- **数据处理**：pandas, numpy
- **分子处理**：RDKit
- **机器学习**：scikit-learn, LightGBM, RandomForest
- **可解释性**：SHAP
- **可视化**：matplotlib, seaborn

---

## 📝 注意事项

1. **路径问题**：所有脚本已更新为相对路径，请在`scripts/`目录下运行
2. **数据路径**：数据文件位于`data/`目录
3. **结果路径**：所有结果保存在`results/`的相应子目录中
4. **依赖问题**：如遇到NumPy版本问题，可能需要降级到NumPy < 2.0

---

## 🔄 下一步

1. **阶段2**：结构拆解（head/linker/tail）
2. **阶段3**：器官靶向预测
3. **特征工程**：基于领域知识的特征设计
4. **模型优化**：集成学习、深度学习等

---

**项目维护者**：AI团队  
**最后更新**：2024-11-19

