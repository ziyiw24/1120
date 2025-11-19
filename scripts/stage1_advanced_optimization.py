"""
阶段1高级优化：尝试多种模型和特征工程方法
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("阶段1高级优化：多模型与特征工程")
print("=" * 60)

# 加载数据
print("\n【加载数据】...")
X = np.load('../results/baseline/X_features.npy')
y = np.load('../results/baseline/y_labels.npy')

print(f"原始特征维度: {X.shape}")
print(f"标签分布: {np.bincount(y)}")

# ============================================================================
# 1. 数据探索：检查特征分布和相关性
# ============================================================================
print("\n【步骤1】数据探索...")

# 检查特征方差
feature_var = np.var(X, axis=0)
zero_var_features = np.sum(feature_var == 0)
print(f"零方差特征数量: {zero_var_features} / {X.shape[1]}")

# 检查特征之间的相关性（采样检查）
if X.shape[1] > 100:
    sample_indices = np.random.choice(X.shape[1], 100, replace=False)
    X_sample = X[:, sample_indices]
    corr_matrix = np.corrcoef(X_sample.T)
    high_corr_pairs = np.sum(np.abs(corr_matrix) > 0.95) - 100  # 减去对角线
    print(f"高相关性特征对（|r|>0.95）: {high_corr_pairs}")

# ============================================================================
# 2. 尝试不同的特征工程方法
# ============================================================================
print("\n【步骤2】特征工程...")

def evaluate_model(X_data, y_data, model, model_name, cv_folds=5):
    """评估模型性能"""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    fold_aucs = []
    fold_accs = []
    
    for train_idx, val_idx in skf.split(X_data, y_data):
        X_train, X_val = X_data[train_idx], X_data[val_idx]
        y_train, y_val = y_data[train_idx], y_data[val_idx]
        
        # 标准化（对于需要标准化的模型）
        if model_name in ['SVM', 'Logistic']:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)
        
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        y_pred = model.predict(X_val)
        
        auc = roc_auc_score(y_val, y_pred_proba)
        acc = accuracy_score(y_val, y_pred)
        
        fold_aucs.append(auc)
        fold_accs.append(acc)
    
    return np.mean(fold_aucs), np.std(fold_aucs), np.mean(fold_accs), np.std(fold_accs)

results = []

# 方法1: 原始特征 + 不同模型
print("\n--- 方法1: 原始特征 + 不同模型 ---")

models = {
    'LightGBM': lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                                    num_leaves=50, min_child_samples=3, random_state=42, verbose=-1),
    'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=10, 
                                           min_samples_split=3, random_state=42, n_jobs=-1),
    'SVM': SVC(probability=True, kernel='rbf', C=1.0, gamma='scale', random_state=42),
    'Logistic': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
}

for model_name, model in models.items():
    print(f"  测试 {model_name}...")
    auc_mean, auc_std, acc_mean, acc_std = evaluate_model(X, y, model, model_name)
    results.append({
        'method': f'原始特征_{model_name}',
        'n_features': X.shape[1],
        'mean_auc': auc_mean,
        'std_auc': auc_std,
        'mean_acc': acc_mean,
        'std_acc': acc_std
    })
    print(f"    AUC: {auc_mean:.4f} ± {auc_std:.4f}, Acc: {acc_mean:.4f} ± {acc_std:.4f}")

# 方法2: PCA降维
print("\n--- 方法2: PCA降维 ---")
for n_components in [10, 20, 50, 100]:
    if n_components >= X.shape[0]:
        continue
    print(f"  测试 PCA({n_components})...")
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    explained_var = np.sum(pca.explained_variance_ratio_)
    
    # 使用LightGBM测试
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                             num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
    auc_mean, auc_std, acc_mean, acc_std = evaluate_model(X_pca, y, model, 'LightGBM')
    results.append({
        'method': f'PCA_{n_components}',
        'n_features': n_components,
        'mean_auc': auc_mean,
        'std_auc': auc_std,
        'mean_acc': acc_mean,
        'std_acc': acc_std,
        'explained_var': explained_var
    })
    print(f"    AUC: {auc_mean:.4f} ± {auc_std:.4f}, Acc: {acc_mean:.4f} ± {acc_std:.4f}, 解释方差: {explained_var:.4f}")

# 方法3: 移除零方差特征
print("\n--- 方法3: 移除零方差特征 ---")
non_zero_var_indices = np.where(feature_var > 0)[0]
X_no_zero_var = X[:, non_zero_var_indices]
print(f"  移除后特征数: {X_no_zero_var.shape[1]}")

model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                           num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
auc_mean, auc_std, acc_mean, acc_std = evaluate_model(X_no_zero_var, y, model, 'LightGBM')
results.append({
    'method': '移除零方差',
    'n_features': X_no_zero_var.shape[1],
    'mean_auc': auc_mean,
    'std_auc': auc_std,
    'mean_acc': acc_mean,
    'std_acc': acc_std
})
print(f"    AUC: {auc_mean:.4f} ± {auc_std:.4f}, Acc: {acc_mean:.4f} ± {acc_std:.4f}")

# 方法4: 基于方差的特征选择
print("\n--- 方法4: 基于方差的特征选择 ---")
for n_features in [50, 100, 200]:
    top_var_indices = np.argsort(feature_var)[-n_features:][::-1]
    X_var_selected = X[:, top_var_indices]
    
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                             num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
    auc_mean, auc_std, acc_mean, acc_std = evaluate_model(X_var_selected, y, model, 'LightGBM')
    results.append({
        'method': f'方差选择_{n_features}',
        'n_features': n_features,
        'mean_auc': auc_mean,
        'std_auc': auc_std,
        'mean_acc': acc_mean,
        'std_acc': acc_std
    })
    print(f"    {n_features} features: AUC={auc_mean:.4f} ± {auc_std:.4f}, Acc={acc_mean:.4f} ± {acc_std:.4f}")

# 方法5: 组合特征（Morgan FP + RDKit分开处理）
print("\n--- 方法5: 分别处理Morgan FP和RDKit特征 ---")
X_morgan = X[:, :2048]
X_rdkit = X[:, 2048:]

# 只使用Morgan FP
model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                          num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
auc_mean, auc_std, acc_mean, acc_std = evaluate_model(X_morgan, y, model, 'LightGBM')
results.append({
    'method': '仅Morgan_FP',
    'n_features': X_morgan.shape[1],
    'mean_auc': auc_mean,
    'std_auc': auc_std,
    'mean_acc': acc_mean,
    'std_acc': acc_std
})
print(f"    仅Morgan FP: AUC={auc_mean:.4f} ± {auc_std:.4f}, Acc={acc_mean:.4f} ± {acc_std:.4f}")

# 只使用RDKit descriptors
model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                          num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
auc_mean, auc_std, acc_mean, acc_std = evaluate_model(X_rdkit, y, model, 'LightGBM')
results.append({
    'method': '仅RDKit',
    'n_features': X_rdkit.shape[1],
    'mean_auc': auc_mean,
    'std_auc': auc_std,
    'mean_acc': acc_mean,
    'std_acc': acc_std
})
print(f"    仅RDKit: AUC={auc_mean:.4f} ± {auc_std:.4f}, Acc={acc_mean:.4f} ± {acc_std:.4f}")

# ============================================================================
# 3. 结果汇总和可视化
# ============================================================================
print("\n" + "=" * 60)
print("所有方法结果汇总")
print("=" * 60)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# 找到最佳方法
best_result = results_df.loc[results_df['mean_auc'].idxmax()]
print(f"\n最佳方法:")
print(f"  方法: {best_result['method']}")
print(f"  特征数: {int(best_result['n_features'])}")
print(f"  AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

# 可视化
plt.figure(figsize=(16, 10))

# 1. 所有方法的AUC对比
plt.subplot(2, 3, 1)
methods = results_df['method'].values
aucs = results_df['mean_auc'].values
auc_stds = results_df['std_auc'].values
colors = plt.cm.viridis(np.linspace(0, 1, len(methods)))
plt.barh(range(len(methods)), aucs, xerr=auc_stds, color=colors, alpha=0.7)
plt.yticks(range(len(methods)), methods, fontsize=8)
plt.xlabel('ROC-AUC', fontsize=12)
plt.title('所有方法AUC对比', fontsize=14, fontweight='bold')
plt.axvline(x=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
plt.legend()
plt.grid(axis='x', alpha=0.3)

# 2. PCA方法对比
plt.subplot(2, 3, 2)
pca_results = results_df[results_df['method'].str.startswith('PCA_')]
if len(pca_results) > 0:
    plt.plot(pca_results['n_features'], pca_results['mean_auc'], 'o-', linewidth=2, markersize=8)
    plt.fill_between(pca_results['n_features'], 
                     pca_results['mean_auc'] - pca_results['std_auc'],
                     pca_results['mean_auc'] + pca_results['std_auc'],
                     alpha=0.3)
    plt.xlabel('PCA组件数', fontsize=12)
    plt.ylabel('ROC-AUC', fontsize=12)
    plt.title('PCA降维效果', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5)
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)

# 3. 不同模型对比（原始特征）
plt.subplot(2, 3, 3)
model_results = results_df[results_df['method'].str.startswith('原始特征_')]
if len(model_results) > 0:
    model_names = [m.replace('原始特征_', '') for m in model_results['method']]
    plt.bar(range(len(model_names)), model_results['mean_auc'], 
            yerr=model_results['std_auc'], alpha=0.7, color=colors[:len(model_names)])
    plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
    plt.ylabel('ROC-AUC', fontsize=12)
    plt.title('不同模型对比（原始特征）', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5)
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)

# 4. 特征数量 vs AUC
plt.subplot(2, 3, 4)
plt.scatter(results_df['n_features'], results_df['mean_auc'], 
           s=100, alpha=0.6, c=results_df['mean_auc'], cmap='viridis')
plt.xlabel('特征数量', fontsize=12)
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('特征数量 vs AUC', fontsize=14, fontweight='bold')
plt.colorbar(label='AUC')
plt.grid(alpha=0.3)
plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5)
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)

# 5. 最佳方法的详细评估
plt.subplot(2, 3, 5)
# 使用最佳方法重新评估并绘制ROC曲线
best_method_name = best_result['method']
if 'PCA' in best_method_name:
    n_comp = int(best_method_name.split('_')[1])
    pca = PCA(n_components=n_comp, random_state=42)
    X_best = pca.fit_transform(X)
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                              num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
elif '仅Morgan' in best_method_name:
    X_best = X_morgan
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                              num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
elif '仅RDKit' in best_method_name:
    X_best = X_rdkit
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                              num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)
else:
    X_best = X
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                              num_leaves=50, min_child_samples=3, random_state=42, verbose=-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_preds = []
all_labels = []
for train_idx, val_idx in skf.split(X_best, y):
    X_train, X_val = X_best[train_idx], X_best[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    model.fit(X_train, y_train)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    all_preds.extend(y_pred_proba)
    all_labels.extend(y_val)

fpr, tpr, _ = roc_curve(all_labels, all_preds)
auc = roc_auc_score(all_labels, all_preds)
plt.plot(fpr, tpr, lw=2, label=f'最佳方法 (AUC={auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title(f'ROC曲线（{best_method_name}）', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 6. 方法分类统计
plt.subplot(2, 3, 6)
method_categories = {
    '原始特征': results_df[results_df['method'].str.startswith('原始特征_')]['mean_auc'].mean(),
    'PCA降维': results_df[results_df['method'].str.startswith('PCA_')]['mean_auc'].mean(),
    '特征选择': results_df[results_df['method'].str.contains('选择|移除')]['mean_auc'].mean() if len(results_df[results_df['method'].str.contains('选择|移除')]) > 0 else 0,
    '单独特征': results_df[results_df['method'].str.contains('仅')]['mean_auc'].mean() if len(results_df[results_df['method'].str.contains('仅')]) > 0 else 0
}
categories = [k for k, v in method_categories.items() if not np.isnan(v)]
values = [v for v in method_categories.values() if not np.isnan(v)]
if len(categories) > 0:
    plt.bar(categories, values, alpha=0.7, color=plt.cm.Set3(np.linspace(0, 1, len(categories))))
    plt.ylabel('平均ROC-AUC', fontsize=12)
    plt.title('不同方法类别平均性能', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5)
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('../results/optimization/advanced_optimization_results.png', dpi=300, bbox_inches='tight')
print("\n✓ 高级优化结果图已保存: ../results/optimization/advanced_optimization_results.png")
plt.close()

# 保存结果
results_df.to_csv('../results/optimization/optimization_results_summary.csv', index=False)
print("✓ 结果汇总已保存: ../results/optimization/optimization_results_summary.csv")

# 总结
print("\n" + "=" * 60)
print("优化总结")
print("=" * 60)
print(f"\n原始模型 AUC: 0.5000")
print(f"最佳方法 AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"提升: {best_result['mean_auc'] - 0.5:.4f}")

if best_result['mean_auc'] > 0.7:
    print("\n✓ 找到可学习的模型！可以进入下一阶段。")
elif best_result['mean_auc'] > 0.5:
    print("\n⚠ 模型性能有所提升，但仍未达到可学阈值（0.7）")
    print("  建议：")
    print("  1. 检查数据质量和标签准确性")
    print("  2. 考虑增加样本量")
    print("  3. 尝试更复杂的特征工程（如结构拆解）")
else:
    print("\n✗ 模型性能未提升，可能的原因：")
    print("  1. 数据量太小（48个样本）")
    print("  2. 特征与标签之间缺乏关联")
    print("  3. 需要领域知识指导的特征工程")

print("\n" + "=" * 60)

