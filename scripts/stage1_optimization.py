"""
阶段1模型优化：基于SHAP的特征选择和降维
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import lightgbm as lgb
import shap
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("阶段1模型优化：特征选择与降维")
print("=" * 60)

# 加载数据
print("\n【加载数据】...")
X = np.load('../results/baseline/X_features.npy')
y = np.load('../results/baseline/y_labels.npy')
shap_values = np.load('../results/baseline/shap_values.npy')

print(f"原始特征维度: {X.shape}")
print(f"标签分布: {np.bincount(y)}")

# ============================================================================
# 1. 分析SHAP值，识别最重要特征
# ============================================================================
print("\n【步骤1】分析SHAP值，识别最重要特征...")

# 计算每个特征的平均绝对SHAP值
mean_abs_shap = np.abs(shap_values).mean(0)
feature_importance = pd.DataFrame({
    'feature_idx': range(len(mean_abs_shap)),
    'mean_abs_shap': mean_abs_shap
}).sort_values('mean_abs_shap', ascending=False)

print(f"\nTop 30 最重要特征（基于SHAP）:")
print(feature_importance.head(30))

# 可视化特征重要性分布
plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
top_50 = feature_importance.head(50)
plt.barh(range(len(top_50)), top_50['mean_abs_shap'].values[::-1])
plt.yticks(range(len(top_50)), [f'F{idx}' for idx in top_50['feature_idx'].values[::-1]])
plt.xlabel('平均|SHAP值|', fontsize=12)
plt.title('Top 50 特征重要性（SHAP）', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)

plt.subplot(2, 2, 2)
plt.hist(mean_abs_shap, bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('平均|SHAP值|', fontsize=12)
plt.ylabel('特征数量', fontsize=12)
plt.title('特征重要性分布', fontsize=14, fontweight='bold')
plt.axvline(x=mean_abs_shap.mean(), color='r', linestyle='--', label=f'均值: {mean_abs_shap.mean():.6f}')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(2, 2, 3)
# 累积重要性
sorted_shap = np.sort(mean_abs_shap)[::-1]
if np.sum(sorted_shap) > 0:
    cumulative = np.cumsum(sorted_shap) / np.sum(sorted_shap)
    plt.plot(range(len(cumulative)), cumulative, linewidth=2)
    plt.xlabel('特征数量（按重要性排序）', fontsize=12)
    plt.ylabel('累积重要性比例', fontsize=12)
    plt.title('累积特征重要性', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    # 标记80%和90%的点
    for pct in [0.8, 0.9, 0.95]:
        idx_arr = np.where(cumulative >= pct)[0]
        if len(idx_arr) > 0:
            idx = idx_arr[0]
            plt.axvline(x=idx, color='r', linestyle='--', alpha=0.5)
            plt.text(idx, pct, f'{pct*100:.0f}% ({idx} features)', 
                     rotation=90, verticalalignment='bottom', fontsize=9)
else:
    plt.text(0.5, 0.5, 'SHAP值全为0\n（原始模型未学习到信号）', 
             ha='center', va='center', fontsize=12, transform=plt.gca().transAxes)
    plt.title('累积特征重要性（无数据）', fontsize=14, fontweight='bold')

plt.subplot(2, 2, 4)
# 特征类型分析（前2048是Morgan FP，后200是RDKit descriptors）
morgan_shap = mean_abs_shap[:2048]
rdkit_shap = mean_abs_shap[2048:]
plt.boxplot([morgan_shap, rdkit_shap], labels=['Morgan FP\n(2048维)', 'RDKit Descriptors\n(200维)'])
plt.ylabel('平均|SHAP值|', fontsize=12)
plt.title('不同类型特征的重要性对比', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('../results/optimization/optimization_feature_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ 特征分析图已保存: ../results/optimization/optimization_feature_analysis.png")
plt.close()

# ============================================================================
# 2. 特征选择策略
# ============================================================================
print("\n【步骤2】实施特征选择策略...")

def select_features_by_shap(X, shap_values, top_k=100):
    """基于SHAP值选择Top K特征"""
    mean_abs_shap = np.abs(shap_values).mean(0)
    # 如果SHAP值全为0，则随机选择特征（或使用方差）
    if np.sum(mean_abs_shap) == 0:
        print("  警告: SHAP值全为0，改用方差选择特征")
        feature_var = np.var(X, axis=0)
        top_indices = np.argsort(feature_var)[-top_k:][::-1]
    else:
        top_indices = np.argsort(mean_abs_shap)[-top_k:][::-1]
    return X[:, top_indices], top_indices

def select_features_by_mutual_info(X, y, top_k=100):
    """基于互信息选择Top K特征"""
    selector = SelectKBest(score_func=mutual_info_classif, k=min(top_k, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    return X_selected, selector.get_support(indices=True)

def select_features_by_f_test(X, y, top_k=100):
    """基于F检验选择Top K特征"""
    selector = SelectKBest(score_func=f_classif, k=min(top_k, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    return X_selected, selector.get_support(indices=True)

# 尝试不同的特征数量
feature_counts = [50, 100, 200, 500, 1000]
results = []

print("\n测试不同特征选择方法和特征数量...")

for n_features in feature_counts:
    if n_features > X.shape[1]:
        continue
    
    print(f"\n--- 测试 {n_features} 个特征 ---")
    
    # 方法1: 基于SHAP（如果SHAP值有效）
    if np.sum(np.abs(shap_values)) > 0:
        X_shap, idx_shap = select_features_by_shap(X, shap_values, n_features)
        methods_to_test = [('SHAP', X_shap), ('Mutual_Info', None), ('F_Test', None)]
    else:
        print("  跳过SHAP方法（SHAP值全为0）")
        methods_to_test = [('Mutual_Info', None), ('F_Test', None)]
    
    # 方法2: 基于互信息
    X_mi, idx_mi = select_features_by_mutual_info(X, y, n_features)
    
    # 方法3: 基于F检验
    X_f, idx_f = select_features_by_f_test(X, y, n_features)
    
    # 更新方法列表
    methods_list = []
    for method_name, X_selected in methods_to_test:
        if method_name == 'SHAP' and X_selected is not None:
            methods_list.append(('SHAP', X_shap))
        elif method_name == 'Mutual_Info':
            methods_list.append(('Mutual_Info', X_mi))
        elif method_name == 'F_Test':
            methods_list.append(('F_Test', X_f))
    
    # 对每种方法进行5折交叉验证
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for method_name, X_selected in methods_list:
        fold_aucs = []
        fold_accs = []
        
        for train_idx, val_idx in skf.split(X_selected, y):
            X_train, X_val = X_selected[train_idx], X_selected[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            model = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                num_leaves=31,
                random_state=42,
                verbose=-1
            )
            
            model.fit(X_train, y_train)
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            y_pred = model.predict(X_val)
            
            auc = roc_auc_score(y_val, y_pred_proba)
            acc = accuracy_score(y_val, y_pred)
            
            fold_aucs.append(auc)
            fold_accs.append(acc)
        
        mean_auc = np.mean(fold_aucs)
        std_auc = np.std(fold_aucs)
        mean_acc = np.mean(fold_accs)
        
        results.append({
            'method': method_name,
            'n_features': n_features,
            'mean_auc': mean_auc,
            'std_auc': std_auc,
            'mean_acc': mean_acc,
            'std_acc': np.std(fold_accs)
        })
        
        print(f"  {method_name:12s}: AUC = {mean_auc:.4f} ± {std_auc:.4f}, Acc = {mean_acc:.4f}")

# 转换为DataFrame并找到最佳配置
results_df = pd.DataFrame(results)
print("\n" + "=" * 60)
print("特征选择结果汇总")
print("=" * 60)
print(results_df.to_string(index=False))

# 找到最佳配置
best_result = results_df.loc[results_df['mean_auc'].idxmax()]
print(f"\n最佳配置:")
print(f"  方法: {best_result['method']}")
print(f"  特征数: {int(best_result['n_features'])}")
print(f"  AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

# ============================================================================
# 3. 使用最佳配置重新训练和评估
# ============================================================================
print("\n【步骤3】使用最佳配置重新训练模型...")

# 根据最佳方法选择特征
best_method = best_result['method']
best_n_features = int(best_result['n_features'])

if best_method == 'SHAP':
    X_selected, selected_indices = select_features_by_shap(X, shap_values, best_n_features)
elif best_method == 'Mutual_Info':
    X_selected, selected_indices = select_features_by_mutual_info(X, y, best_n_features)
else:  # F_Test
    X_selected, selected_indices = select_features_by_f_test(X, y, best_n_features)

print(f"选择的特征索引范围: {selected_indices.min()} - {selected_indices.max()}")
print(f"其中Morgan FP特征: {np.sum(selected_indices < 2048)} 个")
print(f"其中RDKit特征: {np.sum(selected_indices >= 2048)} 个")

# 5折交叉验证（详细评估）
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_accuracies = []
fold_aucs = []
fold_predictions = []
fold_true_labels = []
fold_models = []

print("\n进行5折交叉验证（优化后）...")
for fold, (train_idx, val_idx) in enumerate(skf.split(X_selected, y), 1):
    print(f"\n--- Fold {fold}/5 ---")
    
    X_train, X_val = X_selected[train_idx], X_selected[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    # 训练LightGBM（可以尝试稍微调整参数）
    model = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=50,
        min_child_samples=5,
        random_state=42,
        verbose=-1
    )
    
    model.fit(X_train, y_train)
    
    # 预测
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    # 评估
    acc = accuracy_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_pred_proba)
    
    fold_accuracies.append(acc)
    fold_aucs.append(auc)
    fold_predictions.extend(y_pred_proba)
    fold_true_labels.extend(y_val)
    fold_models.append(model)
    
    print(f"  Accuracy: {acc:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")

# 整体结果
mean_acc = np.mean(fold_accuracies)
std_acc = np.std(fold_accuracies)
mean_auc = np.mean(fold_aucs)
std_auc = np.std(fold_aucs)

print("\n" + "=" * 60)
print("优化后模型性能（5折交叉验证）")
print("=" * 60)
print(f"平均 Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
print(f"平均 ROC-AUC: {mean_auc:.4f} ± {std_auc:.4f}")
print("\n各折详细结果:")
for i, (acc, auc) in enumerate(zip(fold_accuracies, fold_aucs), 1):
    print(f"  Fold {i}: Accuracy={acc:.4f}, AUC={auc:.4f}")

# 判断可学性
if mean_auc > 0.85:
    conclusion = "模型可学性：优秀（AUC > 0.85），可进入下一阶段"
elif mean_auc > 0.8:
    conclusion = "模型可学性：良好（AUC > 0.8），可进入下一阶段"
elif mean_auc > 0.7:
    conclusion = "模型可学性：可学（AUC > 0.7），可进入下一阶段"
else:
    conclusion = f"模型可学性：较差（AUC = {mean_auc:.4f}），但相比原始模型有{'提升' if mean_auc > 0.5 else '无提升'}"

print(f"\n{conclusion}")

# ============================================================================
# 4. 可视化对比结果
# ============================================================================
print("\n【步骤4】生成对比可视化...")

plt.figure(figsize=(16, 10))

# 1. 方法对比（不同特征数）
plt.subplot(2, 3, 1)
for method in results_df['method'].unique():
    method_data = results_df[results_df['method'] == method]
    plt.errorbar(method_data['n_features'], method_data['mean_auc'], 
                yerr=method_data['std_auc'], marker='o', label=method, linewidth=2, markersize=8)
plt.xlabel('特征数量', fontsize=12)
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('不同特征选择方法对比', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)
plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='随机')

# 2. ROC曲线（优化后）
plt.subplot(2, 3, 2)
fpr, tpr, _ = roc_curve(fold_true_labels, fold_predictions)
overall_auc = roc_auc_score(fold_true_labels, fold_predictions)
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'优化后 (AUC = {overall_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC曲线（优化后）', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

# 3. 混淆矩阵（优化后）
plt.subplot(2, 3, 3)
y_pred_binary = (np.array(fold_predictions) >= 0.5).astype(int)
cm = confusion_matrix(fold_true_labels, y_pred_binary)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Label 0', 'Label 1'],
            yticklabels=['Label 0', 'Label 1'])
plt.title('混淆矩阵（优化后）', fontsize=14, fontweight='bold')
plt.ylabel('真实标签', fontsize=12)
plt.xlabel('预测标签', fontsize=12)

# 4. 特征数量 vs AUC
plt.subplot(2, 3, 4)
best_method_data = results_df[results_df['method'] == best_method]
plt.plot(best_method_data['n_features'], best_method_data['mean_auc'], 
         'o-', linewidth=2, markersize=8, color='steelblue')
plt.fill_between(best_method_data['n_features'], 
                 best_method_data['mean_auc'] - best_method_data['std_auc'],
                 best_method_data['mean_auc'] + best_method_data['std_auc'],
                 alpha=0.3, color='steelblue')
plt.axvline(x=best_n_features, color='r', linestyle='--', 
            label=f'最佳: {best_n_features} features')
plt.xlabel('特征数量', fontsize=12)
plt.ylabel('ROC-AUC', fontsize=12)
plt.title(f'{best_method}方法：特征数 vs AUC', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# 5. 各折AUC分布
plt.subplot(2, 3, 5)
plt.bar(range(1, 6), fold_aucs, color='steelblue', alpha=0.7)
plt.axhline(y=mean_auc, color='r', linestyle='--', 
            label=f'平均AUC: {mean_auc:.4f}')
plt.xlabel('Fold', fontsize=12)
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('各折AUC分布（优化后）', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.ylim([0, 1])

# 6. 特征重要性（优化后的模型）
plt.subplot(2, 3, 6)
final_model = lgb.LGBMClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=7,
    num_leaves=50,
    min_child_samples=5,
    random_state=42,
    verbose=-1
)
final_model.fit(X_selected, y)
feature_importance_lgb = final_model.feature_importances_
top_20_idx = np.argsort(feature_importance_lgb)[-20:][::-1]
plt.barh(range(len(top_20_idx)), feature_importance_lgb[top_20_idx])
plt.yticks(range(len(top_20_idx)), [f'F{selected_indices[i]}' for i in top_20_idx])
plt.xlabel('Feature Importance', fontsize=12)
plt.title('Top 20 特征重要性（LightGBM）', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('../results/optimization/optimization_results.png', dpi=300, bbox_inches='tight')
print("\n✓ 优化结果对比图已保存: ../results/optimization/optimization_results.png")
plt.close()

# 保存优化后的特征
np.save('../results/optimization/X_features_selected.npy', X_selected)
np.save('../results/optimization/selected_feature_indices.npy', selected_indices)
print("✓ 优化后的特征矩阵已保存: ../results/optimization/X_features_selected.npy")
print("✓ 选择的特征索引已保存: ../results/optimization/selected_feature_indices.npy")

# ============================================================================
# 总结报告
# ============================================================================
print("\n" + "=" * 60)
print("优化总结")
print("=" * 60)
print(f"\n原始模型:")
print(f"  - 特征维度: {X.shape[1]}")
print(f"  - AUC: 0.5000 ± 0.0000")

print(f"\n优化后模型:")
print(f"  - 特征选择方法: {best_method}")
print(f"  - 特征维度: {X_selected.shape[1]} (减少 {X.shape[1] - X_selected.shape[1]} 维)")
print(f"  - AUC: {mean_auc:.4f} ± {std_auc:.4f}")
print(f"  - Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

print(f"\n提升:")
auc_improvement = mean_auc - 0.5
print(f"  - AUC提升: {auc_improvement:.4f} ({auc_improvement*100:.2f}%)")

print(f"\n{conclusion}")

print("\n" + "=" * 60)
print("优化完成！")
print("=" * 60)

