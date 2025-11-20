# 快速参考指南

## 📦 模块导入

### 数据加载
```python
from src.data import load_data, load_features, save_features

# 加载数据
df = load_data(drop_na_fields=['SMILES', 'Label_1'])

# 加载保存的特征
X, y = load_features(
    feature_file=Path("results/baseline/X_features.npy"),
    label_file=Path("results/baseline/y_labels.npy")
)

# 保存特征
save_features(X, save_path, y, label_path)
```

### 特征提取
```python
from src.features import (
    generate_morgan_fingerprint,
    generate_rdkit_descriptors,
    generate_dmpnn_embedding,
    generate_molbert_embedding
)

# Morgan指纹
fp = generate_morgan_fingerprint(smiles)

# RDKit描述符
desc = generate_rdkit_descriptors(smiles)

# D-MPNN embedding
embedding = generate_dmpnn_embedding(smiles)

# MolBERT embedding (批量)
embeddings = generate_molbert_embedding(smiles_list, pooling="cls")
```

### 模型训练和评估
```python
from src.models import train_model, evaluate_model, cross_validate
from src.models.evaluator import ModelEvaluator

# 训练模型
model = train_model(X, y, model_type="lightgbm")

# 评估模型
results = evaluate_model(model, X_test, y_test)

# 交叉验证
cv_results = cross_validate(
    X, y,
    model_type="lightgbm",
    cv_type="stratified",
    return_predictions=True
)

# 可视化评估结果
evaluator = ModelEvaluator()
evaluator.plot_comprehensive_results(
    y_true, y_pred_proba,
    fold_aucs, fold_accuracies,
    save_path="results.png"
)
```

### 工具函数
```python
from src.utils import plot_label_distribution, compute_shap_values, plot_shap_analysis

# 绘制标签分布
plot_label_distribution(df, save_path="distribution.png")

# SHAP分析
shap_values = compute_shap_values(model, X, sample_size=48)
plot_shap_analysis(shap_values, X, save_path="shap.png")
```

### 配置
```python
from src.config.paths import BASELINE_DIR, DATA_FILE
from src.config.settings import RANDOM_STATE, N_FOLDS

# 使用配置的路径
save_path = BASELINE_DIR / "results.png"

# 使用配置的设置
random_state = RANDOM_STATE
n_folds = N_FOLDS
```

## 🔧 常用模式

### 完整的工作流程
```python
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data import load_data, save_features
from src.features import generate_morgan_fingerprint, generate_rdkit_descriptors
from src.models import cross_validate
from src.config.paths import BASELINE_DIR

# 1. 加载数据
df = load_data(drop_na_fields=['SMILES', 'Label_1'])

# 2. 提取特征
fps = [generate_morgan_fingerprint(s) for s in df['SMILES']]
X = np.array(fps)
y = df['Label_1'].values

# 3. 交叉验证
results = cross_validate(X, y, model_type="lightgbm")

# 4. 保存结果
save_features(X, BASELINE_DIR / "X_features.npy", y, BASELINE_DIR / "y_labels.npy")
```

## 📝 模型类型

支持的模型类型：
- `"lightgbm"`: LightGBM分类器
- `"random_forest"`: 随机森林
- `"logistic_regression"`: 逻辑回归

## 🔄 交叉验证类型

- `"stratified"`: 分层K折交叉验证
- `"repeated_stratified"`: 重复分层K折交叉验证

## 📊 评估指标

交叉验证返回的指标：
- `mean_accuracy`: 平均准确率
- `std_accuracy`: 准确率标准差
- `mean_roc_auc`: 平均ROC-AUC
- `std_roc_auc`: ROC-AUC标准差
- `fold_accuracies`: 各折准确率列表
- `fold_aucs`: 各折AUC列表

## 🎨 可视化函数

- `plot_label_distribution()`: 标签分布图
- `plot_roc_curve()`: ROC曲线
- `plot_confusion_matrix()`: 混淆矩阵
- `plot_cv_results()`: 交叉验证结果
- `plot_comprehensive_results()`: 综合结果图
- `plot_shap_analysis()`: SHAP分析图

## ⚙️ 配置参数

主要配置在 `src/config/settings.py`:
- `RANDOM_STATE = 42`: 随机种子
- `N_FOLDS = 5`: 交叉验证折数
- `N_REPEATS = 5`: 重复次数
- `MORGAN_RADIUS = 2`: Morgan指纹半径
- `MORGAN_N_BITS = 2048`: Morgan指纹位数
- `DMPNN_EMBEDDING_DIM = 300`: D-MPNN embedding维度

## 📚 更多信息

- 详细架构说明: [ARCHITECTURE.md](ARCHITECTURE.md)
- 重构总结: [REFACTORING_SUMMARY.md](REFACTORING_SUMMARY.md)
- 项目README: [README.md](README.md)

