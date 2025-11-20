"""
路径配置管理
"""

import os
from pathlib import Path

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()

# 数据路径
DATA_DIR = PROJECT_ROOT / "data"
DATA_FILE = DATA_DIR / "植物源酚醛类LNP.xlsx"

# 结果路径
RESULTS_DIR = PROJECT_ROOT / "results"
BASELINE_DIR = RESULTS_DIR / "baseline"
OPTIMIZATION_DIR = RESULTS_DIR / "optimization"
DMPNN_DIR = RESULTS_DIR / "dmpnn"
MOLBERT_DIR = RESULTS_DIR / "molbert"

# 模型路径
MODELS_DIR = PROJECT_ROOT / "models"

# 确保目录存在
for dir_path in [DATA_DIR, RESULTS_DIR, BASELINE_DIR, OPTIMIZATION_DIR, 
                 DMPNN_DIR, MOLBERT_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

