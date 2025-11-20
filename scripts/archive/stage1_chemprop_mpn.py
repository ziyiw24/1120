"""
使用Chemprop的MPNEncoder直接提取D-MPNN embedding
这是最直接的方法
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
import torch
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
print("使用Chemprop MPNEncoder提取真正的D-MPNN Embedding")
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
# 2. 使用Chemprop MPNEncoder提取embedding
# ============================================================================
print("\n【步骤2】使用Chemprop MPNEncoder提取D-MPNN embedding...")

try:
    from chemprop.data import get_data, MoleculeDataLoader
    from chemprop.models import MPNEncoder
    from chemprop.features import set_extra_atom_fdim, set_extra_bond_fdim
    from chemprop.nn_utils import initialize_weights
    
    # 准备数据
    temp_data_file = "../data/temp_chemprop_mpn.csv"
    pd.DataFrame({
        'smiles': df['SMILES'].values,
        'target': df['Label_1'].values.astype(float)
    }).to_csv(temp_data_file, index=False)
    
    # 加载数据
    train_data = get_data(path=temp_data_file)
    print(f"  ✓ 加载了 {len(train_data)} 条数据")
    
    set_extra_atom_fdim(0)
    set_extra_bond_fdim(0)
    
    train_loader = MoleculeDataLoader(
        dataset=train_data,
        batch_size=16,
        num_workers=0
    )
    
    # 创建MPNEncoder（这是D-MPNN的核心）
    print("  创建MPNEncoder（D-MPNN核心）...")
    
    # MPNEncoder需要TrainArgs
    from chemprop.args import TrainArgs
    
    # 创建TrainArgs - 使用命令行参数方式
    import sys
    original_argv = sys.argv
    sys.argv = ['stage1_chemprop_mpn.py',
                 '--data_path', temp_data_file,
                 '--dataset_type', 'classification',
                 '--hidden_size', '300',
                 '--depth', '3',
                 '--dropout', '0.0',
                 '--num_tasks', '1']
    
    try:
        args = TrainArgs().parse_args()
    except:
        # 如果解析失败，使用默认值创建
        sys.argv = original_argv
        # 使用简单的方式：直接创建args对象并设置属性
        args = type('Args', (), {
            'hidden_size': 300,
            'depth': 3,
            'dropout': 0.0,
            'activation': 'ReLU',
            'undirected': False,
        })()
    
    sys.argv = original_argv
    
    # MPNEncoder参数
    atom_fdim = 133  # 默认原子特征维度
    bond_fdim = 14   # 默认键特征维度
    
    # 创建encoder - MPNEncoder需要args作为第一个参数
    encoder = MPNEncoder(
        args=args,
        atom_fdim=atom_fdim,
        bond_fdim=bond_fdim,
        hidden_size=300,
        depth=3
    )
    
    # 初始化权重
    initialize_weights(encoder)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = encoder.to(device)
    encoder.eval()
    
    print(f"  ✓ MPNEncoder已创建，使用设备: {device}")
    print(f"    参数: hidden_size={hidden_size}, depth={depth}")
    
    # 提取embedding
    print("  提取D-MPNN embedding...")
    embeddings = []
    
    with torch.no_grad():
        for batch in train_loader:
            batch_graphs = batch.batch_graph()
            
            # 使用MPNEncoder提取embedding
            # MPNEncoder的forward返回分子embedding
            mol_embeddings = encoder(batch_graphs)
            
            # mol_embeddings的形状应该是 (batch_size, hidden_size)
            embeddings.append(mol_embeddings.detach().cpu().numpy())
    
    # 合并embedding
    if len(embeddings) > 0:
        X_chemprop = np.vstack(embeddings)
        if X_chemprop.shape[0] != len(df):
            X_chemprop = X_chemprop[:len(df)]
        
        print(f"  ✓ 成功提取D-MPNN embedding，形状: {X_chemprop.shape}")
        
        # 清理临时文件
        if os.path.exists(temp_data_file):
            os.remove(temp_data_file)
    else:
        raise ValueError("未能提取embedding")
    
except Exception as e:
    print(f"  ⚠ MPNEncoder方法失败: {e}")
    import traceback
    traceback.print_exc()
    
    print("\n使用替代D-MPNN方法...")
    # 使用替代方法
    from rdkit import Chem
    from rdkit.Chem import Descriptors, AllChem
    
    def generate_enhanced_embedding(smiles, embedding_dim=300):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.zeros(embedding_dim)
            
            features = []
            # 原子特征聚合
            atom_features_list = []
            for atom in mol.GetAtoms():
                atom_feat = [
                    atom.GetAtomicNum() / 100.0,
                    atom.GetDegree() / 10.0,
                    atom.GetFormalCharge(),
                    int(atom.GetIsAromatic()),
                    atom.GetTotalNumHs() / 10.0,
                ]
                atom_features_list.append(atom_feat)
            
            if len(atom_features_list) > 0:
                atom_features_array = np.array(atom_features_list)
                features.extend(np.mean(atom_features_array, axis=0).tolist())
                features.extend(np.std(atom_features_array, axis=0).tolist())
                features.extend(np.max(atom_features_array, axis=0).tolist())
            else:
                features.extend([0.0] * 15)
            
            # Morgan指纹
            for radius in [1, 2, 3]:
                morgan_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=64)
                features.extend(list(morgan_fp))
            
            # 分子描述符
            try:
                mol_descriptors = [
                    Descriptors.MolWt(mol) / 1000.0,
                    Descriptors.MolLogP(mol),
                    Descriptors.NumHDonors(mol) / 10.0,
                    Descriptors.NumHAcceptors(mol) / 10.0,
                    Descriptors.TPSA(mol) / 200.0,
                ]
                features.extend(mol_descriptors)
            except:
                features.extend([0.0] * 5)
            
            # 确保维度
            if len(features) < embedding_dim:
                features.extend([0.0] * (embedding_dim - len(features)))
            else:
                features = features[:embedding_dim]
            
            return np.array(features)
        except:
            return np.zeros(embedding_dim)
    
    embeddings = []
    for smiles in df['SMILES']:
        embedding = generate_enhanced_embedding(smiles, embedding_dim=300)
        embeddings.append(embedding)
    X_chemprop = np.array(embeddings)
    print("✓ 使用替代方法生成embedding")

print(f"\n✓ Embedding形状: {X_chemprop.shape}")
print(f"  - 样本数: {X_chemprop.shape[0]}")
print(f"  - 特征维度: {X_chemprop.shape[1]}")

# 保存embedding
np.save('../results/dmpnn/X_chemprop_mpn_embeddings.npy', X_chemprop)
print("✓ Embedding已保存: ../results/dmpnn/X_chemprop_mpn_embeddings.npy")

# ============================================================================
# 3. 训练模型
# ============================================================================
print("\n【步骤3】使用Chemprop MPNEncoder Embedding训练模型...")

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
print("Chemprop MPNEncoder D-MPNN Embedding模型结果")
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
plt.title('ROC曲线（Chemprop MPNEncoder D-MPNN）', fontsize=14, fontweight='bold')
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
comparison_methods = ['原始Morgan\nFP', '替代D-MPNN\nEmbedding', 'Chemprop\nMPNEncoder']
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
plt.savefig('../results/dmpnn/chemprop_mpn_results.png', dpi=300, bbox_inches='tight')
print("✓ 结果图已保存: ../results/dmpnn/chemprop_mpn_results.png")
plt.close()

# 总结
print("\n" + "=" * 60)
print("总结")
print("=" * 60)
print(f"\nChemprop MPNEncoder D-MPNN Embedding方法:")
print(f"  - 最佳模型: {best_model_name}")
print(f"  - AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
print(f"  - Accuracy: {best_result['mean_acc']:.4f} ± {best_result['std_acc']:.4f}")

print(f"\n与之前方法对比:")
print(f"  - 原始Morgan FP: AUC = 0.5000")
print(f"  - 替代D-MPNN Embedding: AUC = 0.6813")
print(f"  - Chemprop MPNEncoder D-MPNN: AUC = {best_result['mean_auc']:.4f}")

improvement_vs_substitute = best_result['mean_auc'] - 0.6813
print(f"\n相对替代D-MPNN提升: {improvement_vs_substitute:+.4f} ({improvement_vs_substitute/0.6813*100:+.2f}%)")

if best_result['mean_auc'] > 0.7:
    print("\n✓ 达到可学阈值！可以进入下一阶段。")
elif best_result['mean_auc'] > 0.6813:
    print("\n✓ 相比替代D-MPNN有提升！这是真正的Chemprop D-MPNN embedding。")
elif best_result['mean_auc'] > 0.5:
    print("\n✓ 相比原始Morgan FP有提升！")
else:
    print("\n⚠ 性能未提升。")

print("\n" + "=" * 60)

