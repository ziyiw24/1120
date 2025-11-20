# 植物源酚醛类LNP - AI预测项目

## 📁 项目结构

```
11xiangmu/
├── src/                          # 模块化源代码（新增✨）
│   ├── config/                   # 配置管理
│   │   ├── paths.py              # 路径配置
│   │   └── settings.py           # 项目设置
│   ├── data/                     # 数据加载
│   │   └── loader.py             # 数据加载工具
│   ├── features/                 # 特征提取
│   │   ├── morgan.py             # Morgan指纹
│   │   ├── dmpnn.py              # D-MPNN特征
│   │   └── molbert.py            # MolBERT特征
│   ├── models/                   # 模型训练
│   │   ├── trainer.py            # 训练工具
│   │   └── evaluator.py          # 评估工具
│   └── utils/                    # 工具函数
│       ├── visualization.py      # 可视化
│       └── shap_analysis.py      # SHAP分析
│
├── scripts/                       # Python脚本
│   ├── stage1_baseline_model.py          # 阶段1：Baseline模型（原始）
│   ├── stage1_baseline_refactored.py    # 阶段1：Baseline模型（重构版✨）
│   ├── stage1_optimization.py            # 阶段1：特征选择优化
│   ├── stage1_advanced_optimization.py    # 阶段1：高级优化
│   ├── stage1_dmpnn_embedding.py         # D-MPNN风格embedding（推荐）
│   ├── stage1_final_optimization.py      # 最终优化
│   ├── stage1_molbert_embedding.py       # MolBERT embedding
│   ├── generate_summary.py               # 结果汇总
│   └── archive/                  # 归档的实验性脚本
│
├── data/                          # 原始数据
│   └── 植物源酚醛类LNP.xlsx      # 原始Excel数据（48条样本）
│
├── results/                       # 结果文件
│   ├── baseline/                  # Baseline模型结果
│   ├── optimization/              # 优化方法结果
│   ├── dmpnn/                     # D-MPNN embedding结果
│   └── molbert/                   # MolBERT结果
│
├── docs/                          # 文档
│   ├── QUICKSTART.md              # 快速开始指南
│   ├── STAGE1_README.md           # 阶段1详细说明
│   └── ...
│
├── models/                        # 保存的模型
├── ARCHITECTURE.md                # 架构说明文档（新增✨）
└── requirements.txt               # Python依赖包

```

> 💡 **新架构说明**: 项目已重构为模块化架构，详见 [ARCHITECTURE.md](ARCHITECTURE.md)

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

| 方法 | AUC | CV方法 | 说明 |
|------|-----|--------|------|
| 原始Morgan FP | 0.5000 | 5折 | Baseline（随机水平） |
| RandomForest (原始特征) | 0.6245 | 5折 | 特征选择优化后 |
| D-MPNN Embedding | 0.6813 | 5折 | 接近阈值（可能过于乐观） |
| **PCA(90%) + RandomForest** | **0.5407** | **25折** | **最终最佳（严格评估）** |

### 最佳方法（严格评估）
**PCA(90%) + RandomForest + D-MPNN Embedding**
- AUC: 0.5407 ± 0.1681 (RepeatedStratifiedKFold 5×5)
- 相对提升: +8.1%（相比baseline）
- **状态**: ⚠️ 未达到0.7阈值，但为当前最佳方法

---

## 📖 详细文档

### 📊 实验报告（推荐阅读）
- **[阶段一综合实验报告](docs/STAGE1_COMPREHENSIVE_REPORT.md)** ⭐ - 完整的实验汇总和结论
- **[阶段一实验快速总结](docs/STAGE1_EXPERIMENTS_SUMMARY.md)** - 快速查看所有实验结果

### 📚 专项报告
- **[D-MPNN Embedding方法报告](docs/DMPNN_EMBEDDING_REPORT.md)** - D-MPNN方法的详细分析
- **[模型优化报告](docs/OPTIMIZATION_REPORT.md)** - 特征工程和模型优化结果

### 🚀 使用指南
- **[快速开始指南](docs/QUICKSTART.md)** - 快速上手教程
- **[阶段一任务说明](docs/STAGE1_README.md)** - 阶段一详细任务说明
- **[文档索引](docs/INDEX.md)** - 所有文档的导航索引

---

## 🔧 脚本说明

### 主要脚本

#### stage1_baseline_model.py
- **功能**：使用Morgan FP + RDKit descriptors建立baseline模型
- **输出**：`results/baseline/`目录下的所有文件
- **版本**：原始版本

#### stage1_baseline_refactored.py ⭐新
- **功能**：重构后的baseline模型（使用模块化代码）
- **输出**：`results/baseline/`目录下的所有文件
- **优势**：代码更清晰，易于维护和扩展

#### stage1_dmpnn_embedding.py ⭐推荐
- **功能**：使用D-MPNN思路生成分子embedding
- **输出**：`results/dmpnn/`目录下的文件
- **优势**：特征工程效果好（5折CV: AUC = 0.6813）

#### stage1_molbert_embedding.py
- **功能**：使用MolBERT (ChemBERTa) 生成分子embedding
- **输出**：`results/molbert/`目录下的文件

#### stage1_optimization.py
- **功能**：基于SHAP和特征选择优化模型
- **输出**：`results/optimization/`目录下的文件

#### stage1_advanced_optimization.py
- **功能**：测试多种模型和特征工程方法
- **输出**：`results/optimization/`目录下的对比结果

#### stage1_final_optimization.py ⭐最新
- **功能**：最终优化实验（RepeatedStratifiedKFold + 新模型）
- **输出**：`results/optimization/stage1_final_*`文件
- **优势**：提供更严格的性能评估（25折CV）

### 模块化架构

项目已重构为模块化架构，主要模块包括：
- **config/**: 配置管理（路径、设置）
- **data/**: 数据加载工具
- **features/**: 特征提取（Morgan, D-MPNN, MolBERT）
- **models/**: 模型训练和评估
- **utils/**: 工具函数（可视化、SHAP分析）

详见 [ARCHITECTURE.md](ARCHITECTURE.md)

---

## 📈 结果解读

### 成功标准
- **AUC > 0.7**：任务可学，可进入下一阶段
- **AUC > 0.8**：非常不错
- **AUC > 0.85**：优秀

### 当前状态
- **最佳AUC**: 0.5407 ± 0.1681（RepeatedStratifiedKFold 25折严格评估）
- **状态**: ⚠️ 未达到0.7阈值，但相比baseline有提升
- **建议**：谨慎进入下一阶段，建议先增加样本量或改进特征工程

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

