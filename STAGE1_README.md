# 植物源酚醛类LNP - 阶段1任务说明

## 📌 一、项目背景（简要）

我们有一批植物源酚醛类LNP分子的结构（SMILES）及其体内转染强度（TE），包括不同器官的表达数据。

**目标**：通过AI预测给定新结构是否具有较高的体内转染效率（TE），用于筛选更好的分子结构。

**阶段1目的**：在正式做"结构拆解（head/linker/tail）"和"器官靶向预测"前，快速验证模型是否可学习。

用完整分子的fingerprint embedding → 预测TE（先做Label_1二分类），验证这组结构是否包含可学习的信号。

---

## 📌 二、阶段1任务目标

建立一个"分子结构 → TE高/低（二分类）"的baseline模型，验证任务可学性。

---

## 📌 三、环境配置

### 安装依赖

```bash
pip install -r requirements.txt
```

**注意**：如果`rdkit-pypi`安装失败，可以尝试：
```bash
conda install -c conda-forge rdkit
```

---

## 📌 四、运行阶段1任务

### 执行主脚本

```bash
python stage1_baseline_model.py
```

脚本会自动完成以下4个任务：

### Task 1：数据读取与检查
- ✅ 加载Excel（48条样本）
- ✅ 检查必要字段：SMILES, body, Label_1
- ✅ 统计Label_1分布
- ✅ 生成数据分布可视化图

**输出**：`task1_label_distribution.png`

### Task 2：分子指纹生成
- ✅ 使用RDKit生成Morgan Fingerprint（半径=2，2048 bits）
- ✅ 生成RDKit descriptors（200个物化特征）
- ✅ 合并特征矩阵：48 × 2248

**输出**：`X_features.npy`, `y_labels.npy`

### Task 3：训练二分类模型
- ✅ 使用LightGBMClassifier
- ✅ Stratified 5-Fold Cross Validation
- ✅ 评价指标：Accuracy, ROC-AUC, Confusion Matrix

**成功标准**：
- AUC > 0.7：任务可学
- AUC > 0.8：非常不错
- AUC > 0.85：可进入下一阶段

**输出**：`task3_model_results.png`（包含ROC曲线、混淆矩阵、各折性能分布）

### Task 4：模型可解释性
- ✅ 使用SHAP分析特征贡献
- ✅ 识别最重要的fingerprint特征

**输出**：`task4_shap_analysis.png`, `shap_values.npy`

---

## 📌 五、阶段1交付物

运行完成后，将生成以下文件：

1. **代码文件**
   - `stage1_baseline_model.py` - 主执行脚本

2. **数据文件**
   - `X_features.npy` - 特征矩阵（48 × 2248）
   - `y_labels.npy` - 标签

3. **可视化结果**
   - `task1_label_distribution.png` - 数据分布图
   - `task3_model_results.png` - 模型性能结果（ROC曲线、混淆矩阵等）
   - `task4_shap_analysis.png` - SHAP特征重要性分析

4. **分析结果**
   - `shap_values.npy` - SHAP值

---

## 📌 六、结果解读

### 模型性能判断

脚本运行结束后，会在控制台输出：

```
平均 ROC-AUC: X.XXXX ± X.XXXX
结论：模型可学性：XXX
```

**判断标准**：
- **AUC > 0.85**：优秀，可进入下一阶段
- **AUC > 0.8**：良好，可进入下一阶段
- **AUC > 0.7**：可学，可进入下一阶段
- **AUC < 0.7**：较差，需要进一步分析数据

### 可视化结果说明

1. **task1_label_distribution.png**
   - 左图：Label_1的数量分布
   - 右图：Label_1的比例分布

2. **task3_model_results.png**
   - 左上：整体ROC曲线
   - 右上：混淆矩阵
   - 左下：各折AUC分布
   - 右下：各折Accuracy分布

3. **task4_shap_analysis.png**
   - 上图：Top 20重要特征的SHAP值条形图
   - 下图：SHAP summary plot（特征值分布与SHAP值的关系）

---

## 📌 七、下一步

如果阶段1验证成功（AUC > 0.7），可以进入阶段2：
- 结构拆解（head/linker/tail）
- 器官靶向预测
- 更复杂的模型架构

---

## 📌 八、常见问题

### Q1: RDKit安装失败
**A**: 建议使用conda安装：
```bash
conda install -c conda-forge rdkit
```

### Q2: SHAP计算很慢
**A**: 脚本已优化，使用TreeExplainer（适合LightGBM），并使用采样加速。如果仍慢，可以减少样本量。

### Q3: 中文字体显示问题
**A**: 脚本已设置多种字体fallback。如果仍有问题，可以修改脚本中的字体设置。

---

## 📌 九、技术栈

- **数据处理**：pandas, numpy
- **分子处理**：RDKit
- **机器学习**：scikit-learn, LightGBM
- **可解释性**：SHAP
- **可视化**：matplotlib, seaborn

---

**阶段1完成时间**：约5-10分钟（取决于硬件配置）

