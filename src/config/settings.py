"""
项目设置和常量
"""

import warnings
import matplotlib.pyplot as plt

# 忽略警告
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 实验配置
RANDOM_STATE = 42
N_FOLDS = 5
N_REPEATS = 5  # 用于 RepeatedStratifiedKFold

# 特征提取配置
MORGAN_RADIUS = 2
MORGAN_N_BITS = 2048
RDKIT_DESC_DIM = 200
DMPNN_EMBEDDING_DIM = 300

# 模型配置
LIGHTGBM_PARAMS = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5,
    'num_leaves': 31,
    'random_state': RANDOM_STATE,
    'verbose': -1
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

# 评估阈值
AUC_THRESHOLD_EXCELLENT = 0.85
AUC_THRESHOLD_GOOD = 0.8
AUC_THRESHOLD_LEARNABLE = 0.7

