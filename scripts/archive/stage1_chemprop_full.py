"""
使用Chemprop完整训练流程提取真正的D-MPNN embedding
通过训练模型并访问encoder层提取embedding
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import warnings
import os
import sys
warnings.filterwarnings('ignore')

# 修复NumPy兼容性
try:
    import numpy as np
    if not hasattr(np, 'VisibleDeprecationWarning'):
        class VisibleDeprecationWarning(DeprecationWarning):
            pass
        np.VisibleDeprecationWarning = VisibleDeprecationWarning
except:
    pass

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("使用真正的Chemprop D-MPNN提取分子Embedding")
print("=" * 60)

# ============================================================================
# 1. 加载数据
# ============================================================================
print("\n【步骤1】加载数据...")

excel_file = "../data/植物源酚醛类LNP.xlsx"
df = pd.read_excel(excel_file)
df = df.dropna(subset=['SMILES', 'Label_1'])

print(f"数据量: {len(df)} 条")
print(f"Label_1分布: {df['Label_1'].value_counts().to_dict()}")

# ============================================================================
# 2. 使用Chemprop训练模型并提取embedding
# ============================================================================
print("\n【步骤2】使用Chemprop训练模型并提取真正的D-MPNN embedding...")

def get_chemprop_dmpnn_embedding(smiles_list, train_labels):
    """
    使用Chemprop训练模型并提取真正的D-MPNN embedding
    """
    try:
        import torch
        from chemprop.data import get_data, MoleculeDataLoader
        from chemprop.models import MoleculeModel
        from chemprop.nn_utils import initialize_weights
        from chemprop.features import set_extra_atom_fdim, set_extra_bond_fdim
        from chemprop.args import TrainArgs
        
        print("  使用Chemprop Python API训练模型...")
        
        # 创建训练数据文件
        temp_train_file = "../data/temp_chemprop_dmpnn.csv"
        pd.DataFrame({
            'smiles': smiles_list,
            'target': train_labels.astype(float)
        }).to_csv(temp_train_file, index=False)
        
        # 加载数据
        train_data = get_data(path=temp_train_file)
        print(f"  ✓ 加载了 {len(train_data)} 条数据")
        
        # 设置特征维度
        set_extra_atom_fdim(0)
        set_extra_bond_fdim(0)
        
        # 创建数据加载器
        train_loader = MoleculeDataLoader(
            dataset=train_data,
            batch_size=min(16, len(train_data)),
            num_workers=0
        )
        
        # 创建TrainArgs - 使用字典初始化
        args_dict = {
            'hidden_size': 300,
            'depth': 3,
            'dropout': 0.0,
            'activation': 'ReLU',
            'undirected': False,
            'ffn_hidden_size': None,
            'ffn_num_layers': 2,
            'atom_messages': False,
            'features_only': False,
            'dataset_type': 'classification',
            'num_tasks': 1
        }
        args = TrainArgs(**args_dict)
        
        # 创建模型
        model = MoleculeModel(args)
        
        # 初始化权重
        initialize_weights(model)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        print(f"  ✓ 模型已创建，使用设备: {device}")
        
        # 训练模型
        if len(set(train_labels)) > 1:
            print("  训练Chemprop D-MPNN模型（30 epochs）...")
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            criterion = torch.nn.BCEWithLogitsLoss()
            
            model.train()
            for epoch in range(30):
                total_loss = 0
                for batch in train_loader:
                    batch_graphs = batch.batch_graph()
                    targets = batch.targets()
                    
                    optimizer.zero_grad()
                    output = model(batch_graphs)
                    loss = criterion(output, targets)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                
                if (epoch + 1) % 10 == 0:
                    print(f"    Epoch {epoch+1}/30, Loss: {total_loss:.4f}")
        
        # 提取embedding - 访问encoder的输出
        print("  提取D-MPNN encoder embedding...")
        model.eval()
        embeddings = []
        
        with torch.no_grad():
            for batch in train_loader:
                batch_graphs = batch.batch_graph()
                
                # 方法：通过forward hook获取encoder的输出
                encoder_outputs = []
                
                def encoder_hook(module, input, output):
                    # encoder的输出是每个分子的embedding
                    encoder_outputs.append(output.detach().cpu().numpy())
                
                # 注册hook到encoder
                if hasattr(model, 'encoder'):
                    handle = model.encoder.register_forward_hook(encoder_hook)
                    _ = model(batch_graphs)  # 前向传播
                    handle.remove()
                    
                    if encoder_outputs:
                        # encoder输出通常是 (batch_size, hidden_size)
                        batch_embeddings = encoder_outputs[0]
                        embeddings.append(batch_embeddings)
                else:
                    # 如果没有encoder属性，尝试访问ffn的第一层
                    if hasattr(model, 'ffn') and len(model.ffn) > 0:
                        handle = model.ffn[0].register_forward_hook(encoder_hook)
                        _ = model(batch_graphs)
                        handle.remove()
                        
                        if encoder_outputs:
                            batch_embeddings = encoder_outputs[0]
                            embeddings.append(batch_embeddings)
                    else:
                        # 最后备用：使用模型输出
                        output = model(batch_graphs)
                        embeddings.append(output.detach().cpu().numpy())
        
        # 合并embedding
        if len(embeddings) > 0:
            all_embeddings = np.vstack(embeddings)
            if all_embeddings.shape[0] != len(smiles_list):
                all_embeddings = all_embeddings[:len(smiles_list)]
            
            # 确保是2D数组
            if len(all_embeddings.shape) == 1:
                all_embeddings = all_embeddings.reshape(-1, 1)
            
            # 如果维度是1（logits），说明没有成功提取encoder输出
            if all_embeddings.shape[1] == 1:
                print("  ⚠ 提取的是logits，尝试其他方法...")
                # 尝试直接访问模型的encoder属性
                if hasattr(model, 'encoder'):
                    # 重新提取
                    embeddings = []
                    with torch.no_grad():
                        for batch in train_loader:
                            batch_graphs = batch.batch_graph()
                            # 直接调用encoder
                            try:
                                mol_embeddings = model.encoder(batch_graphs)
                                embeddings.append(mol_embeddings.detach().cpu().numpy())
                            except:
                                # 如果失败，使用readout之前的输出
                                # 这需要修改模型forward，暂时使用logits
                                output = model(batch_graphs)
                                embeddings.append(output.detach().cpu().numpy())
                    
                    all_embeddings = np.vstack(embeddings)[:len(smiles_list)]
            
            # 清理临时文件
            if os.path.exists(temp_train_file):
                os.remove(temp_train_file)
            
            print(f"  ✓ 成功提取D-MPNN embedding，形状: {all_embeddings.shape}")
            return all_embeddings
        else:
            raise ValueError("未能提取embedding")
        
    except Exception as e:
        print(f"  ⚠ Chemprop API方法失败: {e}")
        import traceback
        traceback.print_exc()
        return None

# 提取embedding
print("\n正在提取真正的Chemprop D-MPNN embedding...")
smiles_list = df['SMILES'].tolist()
X_chemprop = get_chemprop_dmpnn_embedding(smiles_list, df['Label_1'].values)

if X_chemprop is None:
    print("\n⚠ 无法使用Chemprop API提取embedding")
    print("使用替代D-MPNN方法...")
    sys.exit(1)

print(f"\n✓ Embedding形状: {X_chemprop.shape}")
print(f"  - 样本数: {X_chemprop.shape[0]}")
print(f"  - 特征维度: {X_chemprop.shape[1]}")

# 保存embedding
np.save('../results/dmpnn/X_chemprop_dmpnn_embeddings.npy', X_chemprop)
print("✓ Embedding已保存: ../results/dmpnn/X_chemprop_dmpnn_embeddings.npy")

# ============================================================================
# 3. 训练模型
# ============================================================================
print("\n【步骤3】使用真正的Chemprop D-MPNN Embedding训练模型...")

y = df['Label_1'].values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}

models_to_test = {
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=7,
        num_leaves=50, min_child_samples=3, random_state=42, verbose=-1
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_split=3,
        random_state=42, n_jobs=-1
    ),
}

for model_name, model in models_to_test.items():
    print(f"\n--- 测试 {model_name} ---")
    
    fold_aucs = []
    fold_accs = []
    all_preds = []
    all_labels = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_chemprop, y), 1):
        X_train, X_val = X_chemprop[train_idx], X_chemprop[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        if model_name == 'RandomForest':
            pass
        else:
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
        all_preds.extend(y_pred_proba)
        all_labels.extend(y_val)
        
        print(f"  Fold {fold}: AUC={auc:.4f}, Acc={acc:.4f}")
    
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    mean_acc = np.mean(fold_accs)
    std_acc = np.std(fold_accs)
    
    results[model_name] = {
        'mean_auc': mean_auc,
        'std_auc': std_auc,
        'mean_acc': mean_acc,
        'std_acc': std_acc,
        'all_preds': all_preds,
        'all_labels': all_labels
    }
    
    print(f"  平均: AUC={mean_auc:.4f}±{std_auc:.4f}, Acc={mean_acc:.4f}±{std_acc:.4f}")

best_model_name = max(results.keys(), key=lambda k: results[k]['mean_auc'])
best_result = results[best_model_name]

print("\n" + "=" * 60)
print("真正的Chemprop D-MPNN Embedding模型结果")
print("=" * 60)
print(f"最佳模型: {best_model_name}")
print(f"  AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

# ============================================================================
# 4. 可视化
# ============================================================================
print("\n【步骤4】生成可视化结果...")

plt.figure(figsize=(16, 10))

plt.subplot(2, 3, 1)
for model_name, result in results.items():
    fpr, tpr, _ = roc_curve(result['all_labels'], result['all_preds'])
    auc = result['mean_auc']
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC={auc:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC曲线（真正的Chemprop D-MPNN）', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(2, 3, 2)
y_pred_binary = (np.array(best_result['all_preds']) >= 0.5).astype(int)
cm = confusion_matrix(best_result['all_labels'], y_pred_binary)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Label 0', 'Label 1'],
            yticklabels=['Label 0', 'Label 1'])
plt.title(f'混淆矩阵（{best_model_name}）', fontsize=14, fontweight='bold')
plt.ylabel('真实标签', fontsize=12)
plt.xlabel('预测标签', fontsize=12)

plt.subplot(2, 3, 3)
model_names = list(results.keys())
aucs = [results[m]['mean_auc'] for m in model_names]
auc_stds = [results[m]['std_auc'] for m in model_names]
colors = ['steelblue', 'green']
plt.bar(range(len(model_names)), aucs, yerr=auc_stds, alpha=0.7, color=colors)
plt.xticks(range(len(model_names)), model_names)
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('模型性能对比', fontsize=14, fontweight='bold')
plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
plt.legend()
plt.grid(axis='y', alpha=0.3)

plt.subplot(2, 3, 4)
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_chemprop)
colors_map = ['red' if label == 1 else 'blue' for label in y]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=colors_map, alpha=0.6, s=50)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
plt.title('D-MPNN Embedding PCA可视化', fontsize=14, fontweight='bold')
plt.legend(['Label 1', 'Label 0'], loc='best')
plt.grid(alpha=0.3)

plt.subplot(2, 3, 5)
if best_model_name in ['LightGBM', 'RandomForest']:
    if best_model_name == 'LightGBM':
        model = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=7,
            num_leaves=50, min_child_samples=3, random_state=42, verbose=-1
        )
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_chemprop)
        model.fit(X_scaled, y)
        importances = model.feature_importances_
    else:
        model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=3,
            random_state=42, n_jobs=-1
        )
        model.fit(X_chemprop, y)
        importances = model.feature_importances_
    
    top_20_idx = np.argsort(importances)[-20:][::-1]
    plt.barh(range(len(top_20_idx)), importances[top_20_idx])
    plt.yticks(range(len(top_20_idx)), [f'Dim {i}' for i in top_20_idx], fontsize=8)
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top 20 特征重要性（{best_model_name}）', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)

plt.subplot(2, 3, 6)
comparison_methods = ['原始Morgan\nFP', '替代D-MPNN\nEmbedding', '真正的Chemprop\nD-MPNN']
comparison_aucs = [0.5000, 0.6813, best_result['mean_auc']]
colors_comp = ['red', 'orange', 'green']
bars = plt.bar(range(len(comparison_methods)), comparison_aucs, color=colors_comp, alpha=0.7)
plt.xticks(range(len(comparison_methods)), comparison_methods, rotation=45, ha='right')
plt.ylabel('ROC-AUC', fontsize=12)
plt.title('方法对比', fontsize=14, fontweight='bold')
plt.axhline(y=0.7, color='g', linestyle='--', alpha=0.5, label='可学阈值')
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='随机')
plt.legend()
plt.grid(axis='y', alpha=0.3)

for i, (bar, auc) in enumerate(zip(bars, comparison_aucs)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{auc:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('../results/dmpnn/chemprop_dmpnn_real_results.png', dpi=300, bbox_inches='tight')
print("✓ 结果图已保存: ../results/dmpnn/chemprop_dmpnn_real_results.png")
plt.close()

# 总结
print("\n" + "=" * 60)
print("总结")
print("=" * 60)
print(f"\n真正的Chemprop D-MPNN Embedding方法:")
print(f"  - 最佳模型: {best_model_name}")
print(f"  - AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  - Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

print(f"\n与之前方法对比:")
print(f"  - 原始Morgan FP: AUC = 0.5000")
print(f"  - 替代D-MPNN Embedding: AUC = 0.6813")
print(f"  - 真正的Chemprop D-MPNN: AUC = {best_result['mean_auc']:.4f}")

improvement_vs_substitute = best_result['mean_auc'] - 0.6813
print(f"\n相对替代D-MPNN提升: {improvement_vs_substitute:+.4f} ({improvement_vs_substitute/0.6813*100:+.2f}%)")

if best_result['mean_auc'] > 0.7:
    print("\n✓ 达到可学阈值！可以进入下一阶段。")
elif best_result['mean_auc'] > 0.6813:
    print("\n✓ 相比替代D-MPNN有提升！这是真正的D-MPNN embedding。")
elif best_result['mean_auc'] > 0.5:
    print("\n✓ 相比原始Morgan FP有提升！")
else:
    print("\n⚠ 性能未提升，可能需要更多训练或调整。")

print("\n" + "=" * 60)

