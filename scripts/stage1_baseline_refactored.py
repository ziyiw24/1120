"""
植物源酚醛类LNP - 阶段1 Baseline模型（重构版）
使用模块化代码，更清晰易维护
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from src.data import load_data, save_features
from src.features import generate_morgan_fingerprint, generate_rdkit_descriptors
from src.models import train_model, cross_validate
from src.models.evaluator import ModelEvaluator
from src.utils import plot_label_distribution, compute_shap_values, plot_shap_analysis
from src.config.paths import BASELINE_DIR
from src.config.settings import RANDOM_STATE

print("=" * 60)
print("阶段1：Baseline模型 - 验证任务可学性（重构版）")
print("=" * 60)

# ============================================================================
# 1. 数据加载
# ============================================================================
print("\n【步骤1】数据加载...")

df = load_data(
    required_fields=['SMILES', 'body', 'Label_1'],
    drop_na_fields=['SMILES', 'Label_1']
)

print(f"数据量: {len(df)} 条")
print(f"Label_1分布: {df['Label_1'].value_counts().to_dict()}")

# 可视化标签分布
plot_label_distribution(
    df,
    save_path=BASELINE_DIR / "task1_label_distribution.png"
)
print("✓ 数据分布图已保存")

# ============================================================================
# 2. 特征提取
# ============================================================================
print("\n【步骤2】特征提取...")

print("正在生成Morgan指纹和RDKit描述符...")
morgan_fps = []
rdkit_desc = []

for idx, smiles in enumerate(df['SMILES']):
    if (idx + 1) % 10 == 0:
        print(f"  处理进度: {idx + 1}/{len(df)}")
    
    morgan_fp = generate_morgan_fingerprint(smiles)
    morgan_fps.append(morgan_fp)
    
    rdkit_d = generate_rdkit_descriptors(smiles)
    rdkit_desc.append(rdkit_d)

morgan_fps = np.array(morgan_fps)
rdkit_desc = np.array(rdkit_desc)

# 合并特征
X = np.hstack([morgan_fps, rdkit_desc])
y = df['Label_1'].values

print(f"特征矩阵形状: {X.shape}")

# 保存特征
save_features(
    X, 
    BASELINE_DIR / "X_features.npy",
    y,
    BASELINE_DIR / "y_labels.npy"
)
print("✓ 特征矩阵已保存")

# ============================================================================
# 3. 模型训练和交叉验证
# ============================================================================
print("\n【步骤3】模型训练和交叉验证...")

cv_results = cross_validate(
    X, y,
    model_type="lightgbm",
    cv_type="stratified",
    return_predictions=True
)

mean_acc = cv_results['mean_accuracy']
std_acc = cv_results['std_accuracy']
mean_auc = cv_results['mean_roc_auc']
std_auc = cv_results['std_roc_auc']

print("\n" + "=" * 60)
print("5折交叉验证结果汇总:")
print("=" * 60)
print(f"平均 Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
print(f"平均 ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")

# 可视化结果
evaluator = ModelEvaluator()
evaluator.plot_comprehensive_results(
    np.array(cv_results['true_labels']),
    np.array(cv_results['predictions']),
    cv_results['fold_aucs'],
    cv_results['fold_accuracies'],
    save_path=BASELINE_DIR / "task3_model_results.png"
)
print("✓ 模型结果图已保存")

# 判断可学性
conclusion = evaluator.get_learnability_conclusion(mean_auc)
print(f"\n{conclusion}")

# ============================================================================
# 4. 训练最终模型（用于SHAP分析）
# ============================================================================
print("\n【步骤4】训练最终模型（用于SHAP分析）...")

final_model = train_model(X, y, model_type="lightgbm")
print("✓ 最终模型已训练完成")

# ============================================================================
# 5. SHAP可解释性分析
# ============================================================================
print("\n【步骤5】SHAP可解释性分析...")

shap_values = compute_shap_values(final_model, X, sample_size=48)
plot_shap_analysis(
    shap_values,
    X,
    top_n=20,
    save_path=BASELINE_DIR / "task4_shap_analysis.png"
)
print("✓ SHAP分析图已保存")

# 保存SHAP值
np.save(BASELINE_DIR / "shap_values.npy", shap_values)
print("✓ SHAP值已保存")

# ============================================================================
# 总结报告
# ============================================================================
print("\n" + "=" * 60)
print("阶段1任务完成总结")
print("=" * 60)
print(f"\n1. 数据概况:")
print(f"   - 样本数量: {len(df)}")
print(f"   - 特征维度: {X.shape[1]} (Morgan FP: 2048 + RDKit Descriptors: 200)")

print(f"\n2. 模型性能:")
print(f"   - 平均 Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
print(f"   - 平均 ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")

print(f"\n3. 结论:")
print(f"   {conclusion}")

print(f"\n4. 输出文件:")
print(f"   - {BASELINE_DIR}/task1_label_distribution.png: 数据分布图")
print(f"   - {BASELINE_DIR}/X_features.npy: 特征矩阵")
print(f"   - {BASELINE_DIR}/y_labels.npy: 标签")
print(f"   - {BASELINE_DIR}/task3_model_results.png: 模型结果")
print(f"   - {BASELINE_DIR}/task4_shap_analysis.png: SHAP分析")
print(f"   - {BASELINE_DIR}/shap_values.npy: SHAP值")

print("\n" + "=" * 60)
print("阶段1完成！")
print("=" * 60)

