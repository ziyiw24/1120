# 快速开始指南

## 一键运行阶段1任务

### 1. 安装依赖（首次运行）

```bash
pip install -r requirements.txt
```

如果`rdkit-pypi`安装失败，使用conda：
```bash
conda install -c conda-forge rdkit
```

### 2. 运行脚本

```bash
python stage1_baseline_model.py
```

### 3. 查看结果

运行完成后，检查以下文件：

- ✅ `task1_label_distribution.png` - 数据分布
- ✅ `task3_model_results.png` - 模型性能
- ✅ `task4_shap_analysis.png` - 特征重要性
- ✅ 控制台输出的AUC结果和结论

### 4. 判断结果

查看控制台输出的最后几行：

```
平均 ROC-AUC: X.XXXX ± X.XXXX
结论：模型可学性：XXX
```

**如果AUC > 0.7，说明任务可学，可以进入下一阶段！**

---

## 详细说明

更多信息请查看：`STAGE1_README.md`

