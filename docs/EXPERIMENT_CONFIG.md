# 阶段1实验配置详细说明

本文档详细说明所有实验的具体配置参数，包括数据配置、特征工程、模型参数、交叉验证设置等。

---

## 📋 目录

1. [通用配置](#通用配置)
2. [实验1: Baseline模型](#实验1-baseline模型)
3. [实验2: 特征选择优化](#实验2-特征选择优化)
4. [实验3: 多模型与特征工程对比](#实验3-多模型与特征工程对比)
5. [实验4: 替代D-MPNN Embedding](#实验4-替代d-mpnn-embedding)
6. [实验5: Chemprop Fingerprint](#实验5-chemprop-fingerprint)
7. [实验6: 真正的Chemprop D-MPNN](#实验6-真正的chemprop-d-mpnn)

---

## 🔧 通用配置

### 数据配置

```python
# 数据文件路径
excel_file = "../data/植物源酚醛类LNP.xlsx"

# 数据量
样本数量: 48条
必需字段: ['SMILES', 'body', 'Label_1']
标签分布: Label_1 = {1: 26, 0: 22}  # 相对平衡

# 数据清洗
- 删除SMILES或Label_1为空的样本
- 最终保留: 48条有效样本
```

### 交叉验证配置

```python
# 标准配置（大多数实验使用）
StratifiedKFold(
    n_splits=5,           # 5折交叉验证
    shuffle=True,         # 打乱数据
    random_state=42       # 随机种子（保证可复现）
)

# 部分实验使用（stage1_final_optimization.py）
RepeatedStratifiedKFold(
    n_splits=5,           # 5折
    n_repeats=5,         # 重复5次
    random_state=42       # 随机种子
)
```

### 评估指标

```python
# 主要指标
- ROC-AUC: 主要评估指标
- Accuracy: 准确率
- Confusion Matrix: 混淆矩阵

# 报告格式
- 平均值 ± 标准差（5折交叉验证）
```

### 随机种子

```python
random_state = 42  # 所有实验统一使用42作为随机种子，保证可复现性
```

---

## 📊 实验1: Baseline模型

**脚本**: `stage1_baseline_model.py`

### 特征工程配置

#### Morgan Fingerprint

```python
def generate_morgan_fingerprint(smiles, radius=2, n_bits=2048):
    """
    参数:
        radius: 2          # Morgan指纹半径（默认2）
        n_bits: 2048       # 指纹位数（默认2048）
    """
```

**配置说明**:
- **radius=2**: 行业标准，考虑2跳邻域内的原子
- **n_bits=2048**: 标准指纹长度，平衡信息量和计算效率

#### RDKit Descriptors

```python
def generate_rdkit_descriptors(smiles):
    """
    生成约200个RDKit描述符，包括:
    - 分子量、LogP、TPSA等物化性质
    - 氢键供体/受体数量
    - 可旋转键数量
    - 芳香环数量
    - 拓扑指数等
    """
```

**总特征维度**: 2248 (2048 + 200)

### 模型配置

#### LightGBM

```python
lgb.LGBMClassifier(
    n_estimators=150,        # 树的数量
    learning_rate=0.05,      # 学习率
    max_depth=7,             # 树的最大深度
    num_leaves=50,            # 叶子节点数
    min_child_samples=3,     # 叶子节点最小样本数
    random_state=42,         # 随机种子
    verbose=-1                # 不输出训练过程
)
```

**参数说明**:
- **n_estimators=150**: 适中的树数量，避免过拟合
- **learning_rate=0.05**: 较小的学习率，配合更多树
- **max_depth=7**: 中等深度，平衡复杂度和过拟合
- **num_leaves=50**: 控制模型复杂度
- **min_child_samples=3**: 防止过拟合

### SHAP分析配置

```python
# SHAP分析参数
shap_values = shap.TreeExplainer(model).shap_values(X_train)
# 分析前20个最重要的特征
```

---

## 🔍 实验2: 特征选择优化

**脚本**: `stage1_optimization.py`

### 特征选择方法

#### 1. SHAP值特征选择

```python
# 方法: 基于SHAP值的平均绝对重要性
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
# 选择累积重要性达到95%的特征
```

#### 2. 互信息特征选择

```python
from sklearn.feature_selection import mutual_info_classif

mi_scores = mutual_info_classif(X, y, random_state=42)
# 选择互信息分数最高的特征
```

#### 3. F检验特征选择

```python
from sklearn.feature_selection import f_classif

f_scores, p_values = f_classif(X, y)
# 选择F分数最高的特征
```

### 测试的特征数量

```python
feature_counts = [50, 100, 200, 500, 1000]
# 测试不同数量的特征对模型性能的影响
```

### 模型配置

```python
lgb.LGBMClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=50,
    min_child_samples=3,
    random_state=42,
    verbose=-1
)
```

---

## 🚀 实验3: 多模型与特征工程对比

**脚本**: `stage1_advanced_optimization.py`

### 模型配置

#### 1. LightGBM

```python
lgb.LGBMClassifier(
    n_estimators=200,        # 树数量（比baseline增加）
    learning_rate=0.05,      # 学习率
    max_depth=7,             # 最大深度
    num_leaves=50,            # 叶子节点数
    min_child_samples=3,     # 最小样本数
    random_state=42,
    verbose=-1
)
```

#### 2. RandomForest

```python
RandomForestClassifier(
    n_estimators=200,        # 树数量
    max_depth=10,            # 最大深度（比LightGBM深）
    min_samples_split=3,     # 分裂所需最小样本数
    random_state=42,
    n_jobs=-1                 # 使用所有CPU核心
)
```

**参数说明**:
- **max_depth=10**: 允许更深的树，适合高维特征
- **min_samples_split=3**: 较小的值，允许更细的分裂

#### 3. SVM

```python
SVC(
    probability=True,         # 启用概率预测
    kernel='rbf',             # 径向基函数核
    C=1.0,                    # 正则化参数
    gamma='scale',            # 核函数参数（自动缩放）
    random_state=42
)
```

#### 4. Logistic Regression

```python
LogisticRegression(
    max_iter=1000,           # 最大迭代次数
    random_state=42,
    n_jobs=-1                 # 并行计算
)
```

### 特征工程方法

#### 1. PCA降维

```python
# 测试不同的主成分数量
n_components_list = [10, 20, 50, 100]

PCA(
    n_components=n_components,  # 主成分数量
    random_state=42
)
```

**结果**:
- PCA(10): 解释方差 98.4%
- PCA(20): 解释方差 100%

#### 2. 移除零方差特征

```python
# 移除方差为0的特征
from sklearn.feature_selection import VarianceThreshold
selector = VarianceThreshold(threshold=0.0)
X_selected = selector.fit_transform(X)
# 结果: 从2248维降到100维
```

#### 3. 方差选择

```python
# 选择方差最大的特征
feature_var = np.var(X, axis=0)
top_indices = np.argsort(feature_var)[-n_features:]
```

#### 4. 仅Morgan FP

```python
# 只使用Morgan Fingerprint（2048维）
X_morgan = X[:, :2048]
```

#### 5. 仅RDKit Descriptors

```python
# 只使用RDKit描述符（200维）
X_rdkit = X[:, 2048:]
```

---

## 🎯 实验4: 替代D-MPNN Embedding ⭐最佳

**脚本**: `stage1_dmpnn_embedding.py`

### Embedding生成配置

#### 1. 原子级特征

```python
# 每个原子的特征（8维）
atom_features = [
    atom.GetAtomicNum() / 100.0,      # 原子序数（归一化）
    atom.GetDegree() / 10.0,           # 度数
    atom.GetFormalCharge(),            # 形式电荷
    int(atom.GetIsAromatic()),        # 是否芳香
    atom.GetTotalNumHs() / 10.0,       # 氢原子数
    atom.GetHybridization().real,      # 杂化类型
    atom.GetNumRadicalElectrons() / 10.0,  # 自由基电子
    atom.GetChiralTag().real,         # 手性
]

# 聚合方式（5种）
- mean: 平均值
- std: 标准差
- max: 最大值
- min: 最小值
- sum: 总和

# 总维度: 8 × 5 = 40维
```

#### 2. 键级特征

```python
# 每个键的特征（4维）
bond_features = [
    bond.GetBondType().real,          # 键类型
    int(bond.GetIsAromatic()),         # 是否芳香键
    int(bond.GetIsConjugated()),       # 是否共轭
    bond.GetValenceContrib(...) / 10.0,  # 价贡献
]

# 聚合方式（4种）
- mean, std, max, sum

# 总维度: 4 × 4 = 16维
```

#### 3. 子结构特征（Morgan指纹）

```python
# 不同半径的Morgan指纹
for radius in [1, 2, 3]:
    morgan_fp = AllChem.GetMorganFingerprintAsBitVect(
        mol, 
        radius=radius, 
        nBits=64      # 每个半径64位
    )

# 总维度: 3 × 64 = 192维
```

#### 4. 分子级描述符

```python
# 18个分子描述符
mol_descriptors = [
    MolWt / 1000.0,           # 分子量
    MolLogP,                  # LogP
    NumHDonors / 10.0,        # 氢键供体
    NumHAcceptors / 10.0,     # 氢键受体
    TPSA / 200.0,             # 拓扑极性表面积
    NumRotatableBonds / 20.0,  # 可旋转键
    NumAromaticRings / 10.0,  # 芳香环
    FractionCsp3,             # Csp3比例
    NumSaturatedRings / 10.0, # 饱和环
    NumAliphaticRings / 10.0, # 脂肪环
    BertzCT / 1000.0,         # Bertz复杂度
    Chi0 / 100.0,             # 拓扑指数
    Chi1 / 100.0,
    HallKierAlpha,            # Hall-Kier α
    # ... 等18个描述符
]

# 总维度: 18维
```

#### 5. 图拓扑特征

```python
# 5个图拓扑特征
topology_features = [
    num_atoms / 100.0,        # 原子数
    num_bonds / 100.0,        # 键数
    num_rings / 10.0,         # 环数
    avg_degree,               # 平均度数
    density,                  # 图密度
]

# 总维度: 5维
```

**总Embedding维度**: 40 + 16 + 192 + 18 + 5 = **271维**（填充到300维）

### 模型配置

#### RandomForest（最佳）

```python
RandomForestClassifier(
    n_estimators=200,        # 树数量
    max_depth=10,            # 最大深度
    min_samples_split=3,     # 最小分裂样本数
    random_state=42,
    n_jobs=-1                 # 并行计算
)
```

#### LightGBM

```python
lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=50,
    min_child_samples=3,
    random_state=42,
    verbose=-1
)
```

**注意**: RandomForest不需要特征标准化，LightGBM需要

---

## 🔬 实验5: Chemprop Fingerprint

**脚本**: `stage1_chemprop_fingerprint.py`

### Chemprop Fingerprint配置

```python
from chemprop.features import get_features_generator

# 尝试的fingerprint类型
fingerprint_types = ['morgan', 'rdkit', 'mordred', 'morgan_count']

# 最终使用: morgan
generator = get_features_generator('morgan')

# 生成的fingerprint
# 维度: 2048（与RDKit Morgan FP相同）
```

### 模型配置

与实验4相同（RandomForest和LightGBM）

---

## 🧪 实验6: 真正的Chemprop D-MPNN

**脚本**: `stage1_real_chemprop.py`, `stage1_chemprop_full.py`, `stage1_chemprop_mpn.py`

### Chemprop模型配置（尝试）

```python
# TrainArgs配置
args = {
    'hidden_size': 300,      # 隐藏层大小
    'depth': 3,              # D-MPNN深度（消息传递层数）
    'dropout': 0.0,          # Dropout率
    'activation': 'ReLU',     # 激活函数
    'undirected': False,     # 有向图
    'ffn_hidden_size': None, # FFN隐藏层大小（默认与hidden_size相同）
    'ffn_num_layers': 2,     # FFN层数
    'atom_messages': False,  # 原子消息传递（False表示键消息传递）
    'features_only': False,  # 是否只使用特征（不使用图结构）
    'dataset_type': 'classification',  # 分类任务
    'num_tasks': 1,          # 任务数量
}
```

### 训练配置

```python
# 优化器
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001                 # 学习率
)

# 损失函数
criterion = torch.nn.BCEWithLogitsLoss()  # 二分类交叉熵

# 训练轮数
epochs = 30

# 批次大小
batch_size = min(16, len(train_data))  # 自适应批次大小
```

**注意**: 由于API兼容性问题，此实验未能成功完成

---

## 📈 参数选择理由

### 为什么选择这些参数？

#### 1. 交叉验证: 5折

```python
# 理由:
- 样本量小（48个），5折可以保证每折有足够的验证样本
- 5折是标准做法，平衡计算成本和统计可靠性
- 使用StratifiedKFold保证每折的标签分布一致
```

#### 2. Random Forest: max_depth=10

```python
# 理由:
- 高维特征（2248维）需要较深的树来捕获复杂模式
- 但也不能太深（避免过拟合）
- 10是一个平衡值
```

#### 3. LightGBM: learning_rate=0.05

```python
# 理由:
- 较小的学习率配合更多树（200）可以获得更好的性能
- 0.05是经验值，平衡训练速度和性能
```

#### 4. D-MPNN Embedding: 300维

```python
# 理由:
- 原始特征2248维，但95.6%为零方差
- 300维足够表达有效信息
- 维度适中，不会过度压缩信息
```

#### 5. Morgan Fingerprint: radius=2, nBits=2048

```python
# 理由:
- radius=2是行业标准，考虑2跳邻域
- 2048位是标准长度，平衡信息量和计算效率
```

---

## 🔄 参数对比表

### 模型参数对比

| 参数 | LightGBM | RandomForest | SVM | Logistic |
|------|----------|--------------|-----|----------|
| n_estimators | 200 | 200 | - | - |
| learning_rate | 0.05 | - | - | - |
| max_depth | 7 | 10 | - | - |
| num_leaves | 50 | - | - | - |
| min_child_samples | 3 | - | - | - |
| min_samples_split | - | 3 | - | - |
| C | - | - | 1.0 | - |
| kernel | - | - | 'rbf' | - |
| max_iter | - | - | - | 1000 |

### 特征维度对比

| 方法 | 特征维度 | 说明 |
|------|----------|------|
| Baseline | 2248 | Morgan FP (2048) + RDKit (200) |
| PCA(10) | 10 | 主成分降维 |
| PCA(20) | 20 | 主成分降维 |
| 移除零方差 | 100 | 移除零方差特征 |
| 仅Morgan FP | 2048 | 只使用Morgan指纹 |
| 仅RDKit | 200 | 只使用RDKit描述符 |
| 替代D-MPNN | 300 | D-MPNN风格embedding |
| Chemprop FP | 2048 | Chemprop fingerprint |

---

## 🎯 最佳配置总结

### 最佳方法配置

```python
# 特征工程
方法: 替代D-MPNN Embedding
维度: 300

# 模型
模型: RandomForest
参数:
    n_estimators=200
    max_depth=10
    min_samples_split=3
    random_state=42
    n_jobs=-1

# 交叉验证
方法: StratifiedKFold
n_splits=5
shuffle=True
random_state=42

# 性能
AUC: 0.6813 ± 0.0824
Accuracy: 0.5800 ± 0.1218
```

---

## 📝 配置修改指南

### 如何修改参数进行实验？

#### 1. 修改模型参数

```python
# 例如：增加RandomForest的树数量
RandomForestClassifier(
    n_estimators=500,  # 从200改为500
    max_depth=10,
    min_samples_split=3,
    random_state=42,
    n_jobs=-1
)
```

#### 2. 修改特征维度

```python
# 例如：修改D-MPNN embedding维度
def generate_dmpnn_style_embedding(smiles, embedding_dim=500):  # 从300改为500
    ...
```

#### 3. 修改交叉验证

```python
# 例如：使用10折交叉验证
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
```

#### 4. 修改随机种子

```python
# 注意：修改random_state会影响结果
random_state = 123  # 从42改为123
```

---

## ⚠️ 注意事项

1. **随机种子**: 所有实验使用`random_state=42`，确保可复现性
2. **特征标准化**: 
   - RandomForest不需要标准化
   - LightGBM、SVM、Logistic需要标准化
3. **计算资源**: 
   - RandomForest使用`n_jobs=-1`并行计算
   - 大数据集可能需要调整批次大小
4. **内存使用**: 
   - 高维特征（2248维）会占用较多内存
   - 考虑使用PCA降维或特征选择

---

**文档版本**: v1.0  
**最后更新**: 2024-11-19  
**维护者**: 项目团队

