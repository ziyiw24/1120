# 项目架构说明

## 📁 新的项目结构

```
11xiangmu/
├── src/                          # 模块化源代码（新增）
│   ├── __init__.py
│   ├── config/                   # 配置管理
│   │   ├── __init__.py
│   │   ├── paths.py              # 路径配置
│   │   └── settings.py           # 项目设置和常量
│   ├── data/                     # 数据加载和处理
│   │   ├── __init__.py
│   │   └── loader.py             # 数据加载工具
│   ├── features/                 # 特征提取
│   │   ├── __init__.py
│   │   ├── morgan.py             # Morgan指纹和RDKit描述符
│   │   ├── dmpnn.py              # D-MPNN风格特征
│   │   └── molbert.py            # MolBERT特征
│   ├── models/                   # 模型训练和评估
│   │   ├── __init__.py
│   │   ├── trainer.py            # 模型训练工具
│   │   └── evaluator.py          # 模型评估和可视化
│   └── utils/                    # 工具函数
│       ├── __init__.py
│       ├── visualization.py      # 可视化工具
│       └── shap_analysis.py      # SHAP分析工具
│
├── scripts/                      # 执行脚本
│   ├── stage1_baseline_model.py          # 原始baseline脚本
│   ├── stage1_baseline_refactored.py    # 重构后的baseline脚本（示例）
│   ├── stage1_optimization.py            # 优化脚本
│   ├── stage1_advanced_optimization.py   # 高级优化
│   ├── stage1_dmpnn_embedding.py        # D-MPNN embedding
│   ├── stage1_final_optimization.py      # 最终优化
│   ├── stage1_molbert_embedding.py       # MolBERT embedding
│   ├── generate_summary.py               # 结果汇总
│   └── archive/                  # 归档的实验性脚本
│       ├── stage1_chemprop_*.py
│       └── stage1_real_chemprop.py
│
├── data/                         # 数据文件
├── results/                      # 结果文件
├── models/                       # 保存的模型
├── docs/                         # 文档
└── requirements.txt             # 依赖包
```

## 🎯 架构优势

### 1. 模块化设计
- **配置集中管理**: 所有路径和设置都在 `src/config/` 中
- **功能模块化**: 数据加载、特征提取、模型训练等功能独立成模块
- **易于维护**: 修改功能只需修改对应模块，不影响其他部分

### 2. 代码复用
- **统一接口**: 所有脚本使用相同的模块接口
- **减少重复**: 公共功能提取到模块中，避免代码重复
- **易于扩展**: 添加新功能只需创建新模块

### 3. 清晰的职责划分
- **config/**: 配置管理
- **data/**: 数据相关
- **features/**: 特征工程
- **models/**: 模型相关
- **utils/**: 工具函数

## 📦 模块说明

### config 模块
- `paths.py`: 统一管理所有路径，自动创建目录
- `settings.py`: 项目设置、常量、模型参数等

### data 模块
- `loader.py`: 
  - `load_data()`: 加载Excel数据
  - `load_features()`: 加载保存的特征
  - `save_features()`: 保存特征和标签

### features 模块
- `morgan.py`: Morgan指纹和RDKit描述符
- `dmpnn.py`: D-MPNN风格特征提取
- `molbert.py`: MolBERT (ChemBERTa) 特征提取

### models 模块
- `trainer.py`: 
  - `train_model()`: 训练模型
  - `evaluate_model()`: 评估模型
  - `cross_validate()`: 交叉验证
- `evaluator.py`: 
  - `ModelEvaluator`: 模型评估和可视化类

### utils 模块
- `visualization.py`: 可视化工具
- `shap_analysis.py`: SHAP可解释性分析

## 🔄 使用示例

### 重构前的代码（旧方式）
```python
# 每个脚本都要重复这些代码
excel_file = "../data/植物源酚醛类LNP.xlsx"
df = pd.read_excel(excel_file)
df = df.dropna(subset=['SMILES', 'Label_1'])

# 特征提取代码重复
def generate_morgan_fingerprint(smiles):
    # ... 重复代码 ...
```

### 重构后的代码（新方式）
```python
from src.data import load_data
from src.features import generate_morgan_fingerprint
from src.models import cross_validate

# 简洁清晰
df = load_data(drop_na_fields=['SMILES', 'Label_1'])
morgan_fp = generate_morgan_fingerprint(smiles)
results = cross_validate(X, y)
```

## 🚀 迁移指南

### 对于新脚本
1. 导入需要的模块：`from src.xxx import ...`
2. 使用模块化函数替代重复代码
3. 使用配置中的路径：`from src.config.paths import BASELINE_DIR`

### 对于现有脚本
- 可以逐步重构，先重构一个脚本作为示例（如 `stage1_baseline_refactored.py`）
- 其他脚本可以继续使用原有方式，不影响功能
- 新功能优先使用模块化代码

## 📝 注意事项

1. **路径问题**: 所有脚本需要从项目根目录运行，或使用 `sys.path` 添加项目根目录
2. **导入问题**: 使用 `from src.xxx import ...` 而不是相对导入
3. **向后兼容**: 原有脚本仍然可以正常工作，重构是渐进式的

## 🔮 未来改进

1. **添加单元测试**: 为每个模块添加测试
2. **日志系统**: 统一的日志管理
3. **配置文件**: 使用YAML/JSON配置文件
4. **CLI工具**: 创建命令行工具统一管理脚本执行

