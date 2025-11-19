# 项目结构说明

## 📁 目录结构

```
11xiangmu/
├── data/                          # 原始数据目录
│   └── 植物源酚醛类LNP.xlsx      # 原始Excel数据（48条样本）
│
├── scripts/                       # Python脚本目录
│   ├── stage1_baseline_model.py          # 阶段1：Baseline模型（Morgan FP）
│   ├── stage1_optimization.py            # 阶段1：特征选择优化
│   ├── stage1_advanced_optimization.py    # 阶段1：高级优化（多模型对比）
│   ├── stage1_chemprop_embedding.py       # Chemprop embedding（备用，有兼容性问题）
│   └── stage1_dmpnn_embedding.py           # D-MPNN风格embedding（推荐⭐）
│
├── results/                       # 结果文件目录
│   ├── baseline/                  # Baseline模型结果
│   │   ├── X_features.npy        # 特征矩阵（Morgan FP + RDKit，2248维）
│   │   ├── y_labels.npy          # 标签
│   │   ├── shap_values.npy       # SHAP值
│   │   ├── task1_label_distribution.png  # 数据分布图
│   │   ├── task3_model_results.png        # 模型结果（ROC、混淆矩阵等）
│   │   ├── task4_shap_analysis.png        # SHAP分析图
│   │   └── task4_shap_summary.png         # SHAP summary plot
│   │
│   ├── optimization/              # 优化方法结果
│   │   ├── X_features_selected.npy       # 优化后的特征矩阵
│   │   ├── selected_feature_indices.npy   # 选择的特征索引
│   │   ├── optimization_feature_analysis.png  # 特征分析图
│   │   ├── optimization_results.png            # 优化结果对比
│   │   ├── advanced_optimization_results.png   # 高级优化结果
│   │   └── optimization_results_summary.csv    # 结果汇总表
│   │
│   └── dmpnn/                     # D-MPNN embedding结果
│       ├── X_dmpnn_embeddings.npy         # D-MPNN风格embedding（300维）
│       └── dmpnn_embedding_results.png    # D-MPNN结果可视化
│
├── docs/                          # 文档目录
│   ├── README.md                  # 项目主README（已移动到根目录）
│   ├── QUICKSTART.md              # 快速开始指南
│   ├── STAGE1_README.md           # 阶段1详细说明
│   ├── OPTIMIZATION_REPORT.md     # 优化方法报告
│   ├── DMPNN_EMBEDDING_REPORT.md  # D-MPNN方法详细报告
│   └── PROJECT_STRUCTURE.md       # 本文件（项目结构说明）
│
├── models/                        # 保存的模型目录（当前为空）
│
├── README.md                      # 项目主README（在根目录）
└── requirements.txt               # Python依赖包列表

```

---

## 📝 文件说明

### 数据文件

- **`data/植物源酚醛类LNP.xlsx`**
  - 原始数据文件
  - 包含48条样本的SMILES和标签信息
  - 所有脚本都从该文件读取数据

### 脚本文件

#### 1. `stage1_baseline_model.py`
- **功能**：阶段1的baseline模型
- **方法**：Morgan Fingerprint + RDKit Descriptors
- **输出**：`results/baseline/`目录
- **运行**：`cd scripts && python stage1_baseline_model.py`

#### 2. `stage1_optimization.py`
- **功能**：基于SHAP和特征选择的优化
- **输入**：需要先运行baseline模型生成特征文件
- **输出**：`results/optimization/`目录
- **运行**：`cd scripts && python stage1_optimization.py`

#### 3. `stage1_advanced_optimization.py`
- **功能**：多模型和特征工程方法对比
- **输入**：需要先运行baseline模型
- **输出**：`results/optimization/`目录
- **运行**：`cd scripts && python stage1_advanced_optimization.py`

#### 4. `stage1_dmpnn_embedding.py` ⭐推荐
- **功能**：使用D-MPNN思路生成分子embedding
- **方法**：增强图特征（原子、键、子结构、分子级特征）
- **输出**：`results/dmpnn/`目录
- **性能**：AUC = 0.6813（最佳）
- **运行**：`cd scripts && python stage1_dmpnn_embedding.py`

#### 5. `stage1_chemprop_embedding.py`
- **功能**：使用Chemprop提取embedding（备用）
- **状态**：存在NumPy兼容性问题，暂未使用
- **替代**：使用`stage1_dmpnn_embedding.py`

### 结果文件

#### Baseline结果 (`results/baseline/`)
- `X_features.npy`: 2248维特征矩阵（Morgan FP 2048 + RDKit 200）
- `y_labels.npy`: 标签数组
- `shap_values.npy`: SHAP值
- 各种可视化图片

#### 优化结果 (`results/optimization/`)
- `X_features_selected.npy`: 优化后的特征矩阵
- `optimization_results_summary.csv`: 所有方法的性能对比表
- 各种优化结果可视化

#### D-MPNN结果 (`results/dmpnn/`)
- `X_dmpnn_embeddings.npy`: 300维D-MPNN风格embedding
- `dmpnn_embedding_results.png`: 完整结果可视化

### 文档文件

- **`README.md`** (根目录): 项目主README，包含快速开始和概述
- **`docs/QUICKSTART.md`**: 快速开始指南
- **`docs/STAGE1_README.md`**: 阶段1详细任务说明
- **`docs/OPTIMIZATION_REPORT.md`**: 优化方法详细报告
- **`docs/DMPNN_EMBEDDING_REPORT.md`**: D-MPNN方法详细报告

---

## 🔄 脚本执行顺序

### 推荐流程

1. **运行Baseline模型**（生成基础特征）
   ```bash
   cd scripts
   python stage1_baseline_model.py
   ```

2. **运行D-MPNN Embedding**（推荐，性能最佳）
   ```bash
   cd scripts
   python stage1_dmpnn_embedding.py
   ```

3. **（可选）运行优化方法**
   ```bash
   cd scripts
   python stage1_optimization.py
   python stage1_advanced_optimization.py
   ```

### 依赖关系

```
stage1_baseline_model.py
    ↓ (生成 X_features.npy, y_labels.npy)
    ├── stage1_optimization.py (需要baseline结果)
    └── stage1_advanced_optimization.py (需要baseline结果)

stage1_dmpnn_embedding.py (独立运行，不依赖其他脚本)
```

---

## 📊 路径引用说明

所有脚本已更新为使用相对路径：

- **数据文件**: `../data/植物源酚醛类LNP.xlsx`
- **加载特征**: `../results/baseline/X_features.npy`
- **保存结果**: `../results/{baseline|optimization|dmpnn}/文件名`

**重要**：所有脚本需要在`scripts/`目录下运行！

---

## 🗂️ 文件分类统计

### 按类型分类
- **Python脚本**: 5个
- **数据文件**: 1个（Excel）
- **结果文件**: 
  - NumPy数组: 6个
  - 图片文件: 9个
  - CSV文件: 1个
- **文档文件**: 6个（包括README）

### 按功能分类
- **Baseline相关**: 7个文件
- **优化相关**: 6个文件
- **D-MPNN相关**: 2个文件
- **文档**: 6个文件

---

## ✅ 文件完整性检查

所有文件已正确分类，无丢失：

- ✅ 原始数据文件已移动到`data/`
- ✅ 所有Python脚本已移动到`scripts/`
- ✅ 所有结果文件已分类到`results/`的相应子目录
- ✅ 所有文档已移动到`docs/`
- ✅ 所有脚本的路径引用已更新

---

**最后更新**: 2024-11-19

