# 阶段一综合实验报告

## 📋 实验总览

本报告汇总了阶段一（分子结构 → TE高/低二分类）的所有实验，包括baseline模型、特征工程优化、D-MPNN embedding方法以及最终优化实验。

**实验时间**: 2024-11-19  
**数据集**: 48个植物源酚醛类LNP分子  
**目标**: 验证"分子结构 → TE高/低"任务的可学性（AUC ≥ 0.7）

---

## 📊 实验一：Baseline模型（原始特征）

### 实验设置
- **特征**: Morgan Fingerprint (2048 bits) + RDKit Descriptors (200个)
- **总特征数**: 2248维
- **模型**: LightGBM
- **交叉验证**: StratifiedKFold (5折)
- **评估指标**: ROC-AUC, Accuracy

### 实验结果
| 指标 | 数值 |
|------|------|
| **AUC** | **0.5000 ± 0.0000** |
| **Accuracy** | 0.5422 ± 0.0381 |
| **结论** | ❌ 随机猜测水平，无学习信号 |

### 关键发现
1. **数据质量问题**：
   - 2148/2248 (95.6%) 的特征为零方差
   - 仅100个特征有实际方差
   - 大量冗余特征导致模型无法学习

2. **SHAP分析**：
   - SHAP值全为0
   - 模型未学习到任何有效信号

---

## 📊 实验二：模型与特征工程优化

### 实验设置
- **特征**: 原始特征（2248维）
- **交叉验证**: StratifiedKFold (5折)
- **测试方法**: 
  - 不同模型（RandomForest, LightGBM, SVM, Logistic Regression）
  - PCA降维（10, 20, 50, 100维）
  - 特征选择（移除零方差、方差选择）
  - 单独特征类型（仅Morgan FP、仅RDKit）

### 实验结果

#### 2.1 不同模型对比（原始特征）

| 模型 | AUC | Accuracy | 标准差 | 相对Baseline提升 |
|------|-----|----------|--------|----------------|
| **RandomForest** | **0.6245** | 0.5844 | ±0.1757 | **+24.9%** |
| PCA(20) + LightGBM | 0.6228 | 0.6511 | ±0.2320 | +24.6% |
| LightGBM | 0.5803 | 0.6067 | ±0.1425 | +16.1% |
| Logistic Regression | 0.5292 | 0.5622 | ±0.0870 | +5.8% |
| SVM | 0.3872 | 0.5422 | ±0.1427 | -22.6% |

**结论**: RandomForest在原始特征上表现最好，说明树模型更适合处理高维稀疏特征。

#### 2.2 PCA降维效果

| 主成分数 | AUC | Accuracy | 解释方差 |
|---------|-----|----------|---------|
| 10 | 0.5898 | 0.5889 | 98.4% |
| **20** | **0.6228** | 0.6511 | **100%** |
| 50 | - | - | - |
| 100 | - | - | - |

**结论**: 20个主成分即可保留所有信息，PCA降维有效。

#### 2.3 特征选择效果

| 方法 | 特征数 | AUC | 结论 |
|------|--------|-----|------|
| 移除零方差 | 100 | 0.5803 | 效果有限 |
| 方差选择(50) | 50 | 0.5745 | 效果有限 |
| 方差选择(100) | 100 | 0.5745 | 效果有限 |
| 方差选择(200) | 200 | 0.5745 | 效果有限 |

**结论**: 特征选择效果有限，不如直接使用RandomForest。

#### 2.4 单独特征类型

| 特征类型 | 特征数 | AUC | 结论 |
|---------|--------|-----|------|
| 仅Morgan FP | 2048 | 0.5803 | 包含主要信息 |
| 仅RDKit | 200 | 0.5000 | 无信号 |

**结论**: Morgan FP包含主要预测信息，RDKit描述符无贡献。

### 实验二总结
- ✅ **最佳方法**: RandomForest（原始特征），AUC = 0.6245
- ✅ **提升**: 相对baseline提升24.9%
- ⚠️ **未达到阈值**: AUC = 0.6245 < 0.7
- ⚠️ **高方差**: 标准差较大（±0.1757），模型不稳定

---

## 📊 实验三：D-MPNN Embedding方法

### 实验设置
- **方法**: 增强的图特征方法（模拟D-MPNN思路）
- **特征组成**:
  1. 原子级特征聚合（8个特征 × 5种聚合 = 40维）
  2. 键级特征聚合（4个特征 × 4种聚合 = 16维）
  3. 子结构特征（Morgan指纹，半径1/2/3，各64 bits = 192维）
  4. 分子级描述符（18个经典描述符）
  5. 图拓扑特征（5个特征）
- **总维度**: 300维
- **模型**: RandomForest, LightGBM
- **交叉验证**: StratifiedKFold (5折)

### 实验结果

| 模型 | AUC | Accuracy | 标准差 |
|------|-----|----------|--------|
| **RandomForest** | **0.6813** | 0.5800 | ±0.0824 |
| LightGBM | 0.5517 | 0.5622 | ±0.0576 |

### 方法对比

| 方法 | AUC | 相对提升 |
|------|-----|----------|
| 原始Morgan FP | 0.5000 | - |
| RandomForest (原始特征) | 0.6245 | +24.9% |
| **D-MPNN Embedding** | **0.6813** | **+36.3%** (相对Morgan) |

### 实验三总结
- ✅ **D-MPNN思路有效**: AUC从0.5000提升到0.6813，提升36.3%
- ✅ **接近可学阈值**: AUC = 0.6813，非常接近0.7
- ✅ **特征维度优化**: 300维比2248维更紧凑
- ⚠️ **未达到阈值**: AUC = 0.6813 < 0.7
- ⚠️ **模型稳定性**: 标准差较大（±0.0824）

---

## 📊 实验四：最终优化（RepeatedStratifiedKFold + 新模型）

### 实验设置
- **基础**: D-MPNN Embedding (300维)
- **交叉验证**: RepeatedStratifiedKFold (5×5 = 25折)
- **任务**:
  1. 重新评估 D-MPNN + RandomForest
  2. 极端样本二分类（Label_2 = 0 vs 2）
  3. 测试三种新模型组合
  4. 记录阶段一最终baseline

### 实验结果

#### 4.1 RepeatedStratifiedKFold (5×5) 重新评估

| 方法 | AUC | Accuracy | 标准差 |
|------|-----|----------|--------|
| D-MPNN + RandomForest | **0.5224** | 0.5236 | ±0.1899 |

**关键发现**:
- 使用更严格的25折交叉验证后，AUC从0.6813降至0.5224
- 标准差增大（±0.1899），说明模型稳定性较差
- **结论**: 之前的5折结果可能过于乐观，RepeatedStratifiedKFold提供了更严格的评估

#### 4.2 极端样本二分类

| 方法 | AUC | Accuracy | 标准差 | 样本数 |
|------|-----|----------|--------|--------|
| Label_2 = 0 vs 2 | **0.3340** | 0.6467 | ±0.2010 | 30 |

**关键发现**:
- 只保留Label_2 = 0 (22个) vs 2 (8个)的样本
- AUC大幅下降至0.3340
- 相对原始RF下降36.06%
- **结论**: 极端样本二分类效果不佳，可能因为样本不平衡

#### 4.3 三种新模型组合

| 模型组合 | AUC | Accuracy | 标准差 |
|---------|-----|----------|--------|
| **PCA(90%) + RandomForest** | **0.5407** | 0.5396 | ±0.1681 |
| PCA(95%) + RandomForest | 0.5398 | 0.5396 | ±0.1683 |
| StandardScaler + LogisticRegression | 0.5114 | 0.5329 | ±0.2006 |
| StandardScaler + SVM(RBF) | 0.4974 | 0.4209 | ±0.1915 |

**关键发现**:
- PCA降维到2个主成分（保留90%方差）后，AUC提升至0.5407
- PCA方法表现最好，且方差更小（±0.1681）
- LogisticRegression和SVM表现较差

#### 4.4 所有方法汇总（RepeatedStratifiedKFold 5×5）

| 方法 | AUC | Accuracy | 标准差 |
|------|-----|----------|--------|
| **PCA(90%) + RandomForest** | **0.5407** | 0.5396 | ±0.1681 |
| PCA(95%) + RandomForest | 0.5398 | 0.5396 | ±0.1683 |
| D-MPNN + RandomForest | 0.5224 | 0.5236 | ±0.1899 |
| StandardScaler + LogisticRegression | 0.5114 | 0.5329 | ±0.2006 |
| StandardScaler + SVM(RBF) | 0.4974 | 0.4209 | ±0.1915 |
| Extreme Binary (Label_2: 0 vs 2) | 0.3340 | 0.6467 | ±0.2010 |

### 实验四总结
- ✅ **最佳方法**: PCA(90%) + RandomForest，AUC = 0.5407
- ⚠️ **未达到阈值**: AUC = 0.5407 < 0.7，距离目标0.1593
- ⚠️ **评估更严格**: RepeatedStratifiedKFold显示模型性能低于预期
- ⚠️ **模型稳定性**: 所有方法的方差都较大（±0.16-0.20）

---

## 📈 所有实验对比总结

### 方法性能演进

| 实验阶段 | 最佳方法 | AUC | 评估方法 | 相对Baseline提升 |
|---------|---------|-----|---------|----------------|
| **实验一** | LightGBM (原始特征) | 0.5000 | 5折CV | - |
| **实验二** | RandomForest (原始特征) | 0.6245 | 5折CV | +24.9% |
| **实验三** | RandomForest + D-MPNN | 0.6813 | 5折CV | +36.3% |
| **实验四** | PCA(90%) + RandomForest | **0.5407** | **25折CV** | +8.1% |

**重要发现**: 
- 使用RepeatedStratifiedKFold (25折)后，性能评估更严格
- 之前的5折结果可能过于乐观
- 最终最佳方法AUC = 0.5407，未达到0.7阈值

### 交叉验证方法对比

| 评估方法 | D-MPNN + RF AUC | 说明 |
|---------|----------------|------|
| StratifiedKFold (5折) | 0.6813 ± 0.0824 | 可能过于乐观 |
| **RepeatedStratifiedKFold (25折)** | **0.5224 ± 0.1899** | **更严格的评估** |

**结论**: RepeatedStratifiedKFold提供了更可靠、更保守的性能估计。

---

## 🎯 核心结论

### 1. 任务可学性评估

**结论**: ⚠️ **部分可学，但未达到0.7阈值**

- 最佳方法AUC = 0.5407（RepeatedStratifiedKFold 25折）
- 距离目标阈值0.7还有0.1593的差距
- 相比随机猜测（0.5）有提升，但提升有限

### 2. 数据质量分析

**主要问题**:
1. **样本量小**: 仅48个样本，限制了模型学习能力
2. **特征稀疏**: 95.6%的特征为零方差
3. **标签分布**: Label_1分布相对平衡（22 vs 26），但Label_2分布不平衡（0:22, 1:18, 2:8）

### 3. 特征工程效果

**有效方法**:
- ✅ **D-MPNN Embedding**: 300维特征比2248维更有效
- ✅ **PCA降维**: 2个主成分即可保留90%方差
- ✅ **RandomForest**: 树模型最适合处理高维稀疏特征

**无效方法**:
- ❌ **特征选择**: 移除零方差、方差选择效果有限
- ❌ **RDKit描述符**: 单独使用无信号
- ❌ **极端样本二分类**: 样本不平衡导致性能下降

### 4. 模型选择建议

**推荐方法**: **PCA(90%) + RandomForest + D-MPNN Embedding**
- AUC = 0.5407 ± 0.1681
- 方差相对较小
- 特征维度合理（2维）

### 5. 评估方法建议

**推荐**: **RepeatedStratifiedKFold (5×5)**
- 提供更严格的性能评估
- 25折交叉验证更可靠
- 能更好地反映模型真实性能

---

## ⚠️ 局限性分析

### 1. 样本量限制
- **问题**: 仅48个样本，难以训练复杂模型
- **影响**: 模型容易过拟合，性能不稳定
- **建议**: 增加样本量至100+，或使用数据增强

### 2. 特征质量问题
- **问题**: 95.6%的特征为零方差
- **影响**: 大量冗余特征干扰模型学习
- **建议**: 使用D-MPNN Embedding等特征工程方法

### 3. 模型稳定性
- **问题**: 所有方法的方差都较大（±0.16-0.20）
- **影响**: 模型性能不稳定，难以可靠预测
- **建议**: 增加正则化，或使用模型集成

### 4. 未达到目标阈值
- **问题**: 最佳AUC = 0.5407 < 0.7
- **影响**: 任务可学性存疑
- **建议**: 
  - 增加样本量
  - 改进特征工程（如结构拆解）
  - 考虑使用领域知识

---

## 💡 改进建议

### 短期建议（1-2周）
1. **增加样本量**: 收集更多数据，目标100+样本
2. **检查标签质量**: 验证Label_1和Label_2的标注准确性
3. **特征工程优化**: 
   - 尝试更多D-MPNN变体
   - 考虑分子子结构特征
   - 添加物化性质特征

### 中期建议（1-2月）
1. **结构拆解方法**: 进入阶段2，尝试head/linker/tail拆解
2. **模型集成**: 尝试RandomForest + LightGBM集成
3. **超参数优化**: 对最佳方法进行网格搜索

### 长期建议（3-6月）
1. **领域知识**: 结合LNP分子的生物学知识设计特征
2. **深度学习方法**: 如果样本量增加，尝试图神经网络（GNN）
3. **多任务学习**: 同时预测多个器官的TE

---

## 📁 生成文件清单

### 数据文件
- `results/baseline/X_features.npy` - 原始特征矩阵（48 × 2248）
- `results/baseline/y_labels.npy` - 标签向量
- `results/dmpnn/X_dmpnn_embeddings.npy` - D-MPNN Embedding（48 × 300）
- `results/optimization/X_features_selected.npy` - 优化后的特征矩阵
- `results/optimization/selected_feature_indices.npy` - 选择的特征索引

### 结果文件
- `results/optimization/stage1_final_baseline.json` - 阶段一最终baseline记录
- `results/optimization/stage1_final_optimization_summary.csv` - 最终优化结果汇总
- `results/optimization/optimization_results_summary.csv` - 优化实验汇总

### 可视化文件
- `results/baseline/task1_label_distribution.png` - 标签分布
- `results/baseline/task3_model_results.png` - Baseline模型结果
- `results/baseline/task4_shap_analysis.png` - SHAP分析
- `results/dmpnn/dmpnn_embedding_results.png` - D-MPNN结果
- `results/optimization/optimization_results.png` - 优化结果
- `results/optimization/advanced_optimization_results.png` - 高级优化结果
- `results/optimization/stage1_final_optimization_results.png` - 最终优化结果

---

## 📊 实验时间线

1. **实验一** (Baseline): LightGBM + 原始特征 → AUC = 0.5000
2. **实验二** (优化): RandomForest + 原始特征 → AUC = 0.6245
3. **实验三** (D-MPNN): RandomForest + D-MPNN Embedding → AUC = 0.6813 (5折)
4. **实验四** (最终优化): PCA(90%) + RandomForest → AUC = 0.5407 (25折)

---

## 🎯 最终结论

### 任务可学性
⚠️ **部分可学，但未达到0.7阈值**

- 最佳方法: **PCA(90%) + RandomForest + D-MPNN Embedding**
- 最佳AUC: **0.5407 ± 0.1681** (RepeatedStratifiedKFold 25折)
- 相对Baseline提升: +8.1%
- 距离目标阈值: 0.1593

### 是否进入下一阶段？
**建议**: ⚠️ **谨慎进入**

**理由**:
1. 当前性能未达到0.7阈值，任务可学性存疑
2. 样本量太小（48个），模型稳定性差
3. 如果必须进入阶段2，建议：
   - 使用当前最佳方法作为baseline
   - 在阶段2中继续优化特征工程
   - 考虑结构拆解是否能带来性能提升

### 下一步行动
1. **如果继续阶段1**: 增加样本量，改进特征工程
2. **如果进入阶段2**: 使用PCA(90%) + RandomForest作为baseline，尝试结构拆解方法
3. **长期**: 结合领域知识，设计更有效的特征

---

**报告生成时间**: 2024-11-19  
**实验脚本**: 
- `stage1_baseline_model.py`
- `stage1_optimization.py`
- `stage1_advanced_optimization.py`
- `stage1_dmpnn_embedding.py`
- `stage1_final_optimization.py`

**最佳方法**: PCA(90%) + RandomForest + D-MPNN Embedding  
**最佳AUC**: 0.5407 ± 0.1681 (RepeatedStratifiedKFold 5×5)

