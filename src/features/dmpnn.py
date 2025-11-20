"""
D-MPNN风格特征提取
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import AllChem

from ..config.settings import DMPNN_EMBEDDING_DIM


def generate_dmpnn_embedding(smiles: str, embedding_dim: int = None) -> np.ndarray:
    """
    生成D-MPNN风格的分子embedding
    结合原子特征、键特征、子结构特征等
    
    参数:
        smiles: SMILES字符串
        embedding_dim: embedding维度，默认使用配置值
    
    返回:
        numpy数组: D-MPNN风格embedding向量
    """
    if embedding_dim is None:
        embedding_dim = DMPNN_EMBEDDING_DIM
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(embedding_dim)
        
        features = []
        
        # ===== 1. 原子级特征（模拟D-MPNN的原子embedding）=====
        atom_features_list = []
        for atom in mol.GetAtoms():
            atom_feat = [
                atom.GetAtomicNum() / 100.0,  # 原子序数（归一化）
                atom.GetDegree() / 10.0,       # 度数
                atom.GetFormalCharge(),        # 形式电荷
                int(atom.GetIsAromatic()),     # 是否芳香
                atom.GetTotalNumHs() / 10.0,   # 氢原子数
                atom.GetHybridization().real,  # 杂化类型
                atom.GetNumRadicalElectrons() / 10.0,  # 自由基电子
                atom.GetChiralTag().real,      # 手性
            ]
            atom_features_list.append(atom_feat)
        
        # 聚合原子特征（使用统计量）
        if len(atom_features_list) > 0:
            atom_features_array = np.array(atom_features_list)
            # 使用多种聚合方式
            atom_mean = np.mean(atom_features_array, axis=0)
            atom_std = np.std(atom_features_array, axis=0)
            atom_max = np.max(atom_features_array, axis=0)
            atom_min = np.min(atom_features_array, axis=0)
            atom_sum = np.sum(atom_features_array, axis=0)
            
            features.extend(atom_mean.tolist())
            features.extend(atom_std.tolist())
            features.extend(atom_max.tolist())
            features.extend(atom_min.tolist())
            features.extend(atom_sum.tolist())
        else:
            features.extend([0.0] * 40)  # 8个特征 × 5种聚合 = 40
        
        # ===== 2. 键级特征（模拟D-MPNN的键embedding）=====
        bond_features_list = []
        for bond in mol.GetBonds():
            bond_feat = [
                bond.GetBondType().real,       # 键类型
                int(bond.GetIsAromatic()),      # 是否芳香键
                int(bond.GetIsConjugated()),   # 是否共轭
                bond.GetValenceContrib(bond.GetBeginAtom()) / 10.0,  # 价贡献
            ]
            bond_features_list.append(bond_feat)
        
        # 聚合键特征
        if len(bond_features_list) > 0:
            bond_features_array = np.array(bond_features_list)
            bond_mean = np.mean(bond_features_array, axis=0)
            bond_std = np.std(bond_features_array, axis=0)
            bond_max = np.max(bond_features_array, axis=0)
            bond_sum = np.sum(bond_features_array, axis=0)
            
            features.extend(bond_mean.tolist())
            features.extend(bond_std.tolist())
            features.extend(bond_max.tolist())
            features.extend(bond_sum.tolist())
        else:
            features.extend([0.0] * 16)  # 4个特征 × 4种聚合 = 16
        
        # ===== 3. 子结构特征（模拟消息传递）=====
        # 使用不同半径的Morgan指纹
        for radius in [1, 2, 3]:
            morgan_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=64)
            features.extend(list(morgan_fp))
        
        # ===== 4. 分子级描述符 =====
        mol_descriptors = []
        try:
            mol_descriptors.extend([
                Descriptors.MolWt(mol) / 1000.0,
                Descriptors.MolLogP(mol),
                Descriptors.NumHDonors(mol) / 10.0,
                Descriptors.NumHAcceptors(mol) / 10.0,
                Descriptors.TPSA(mol) / 200.0,
                Descriptors.NumRotatableBonds(mol) / 20.0,
                Descriptors.NumAromaticRings(mol) / 10.0,
            ])
            # 尝试FractionCsp3，如果不存在则跳过
            try:
                mol_descriptors.append(Descriptors.FractionCsp3(mol))
            except:
                mol_descriptors.append(0.0)  # 占位符
            
            mol_descriptors.extend([
                Descriptors.NumSaturatedRings(mol) / 10.0,
                Descriptors.NumAliphaticRings(mol) / 10.0,
                Descriptors.BertzCT(mol) / 1000.0,
                Descriptors.Chi0(mol) / 100.0,
                Descriptors.Chi1(mol) / 100.0,
                Descriptors.HallKierAlpha(mol),
                rdMolDescriptors.CalcNumHeteroatoms(mol) / 50.0,
                rdMolDescriptors.CalcNumRings(mol) / 10.0,
                rdMolDescriptors.CalcNumSaturatedRings(mol) / 10.0,
                rdMolDescriptors.CalcNumAromaticRings(mol) / 10.0,
            ])
        except Exception:
            # 如果某些描述符失败，用0填充
            mol_descriptors = [0.0] * 18
        
        features.extend(mol_descriptors)
        
        # ===== 5. 图拓扑特征 =====
        # 路径特征
        num_atoms = mol.GetNumAtoms()
        num_bonds = mol.GetNumBonds()
        num_rings = rdMolDescriptors.CalcNumRings(mol)
        
        graph_features = [
            num_atoms / 200.0,
            num_bonds / 200.0,
            num_rings / 10.0,
            num_atoms / max(num_bonds, 1),  # 原子/键比
            num_rings / max(num_atoms, 1),  # 环密度
        ]
        features.extend(graph_features)
        
        # 确保维度正确
        if len(features) < embedding_dim:
            # 使用PCA或其他方法扩展到目标维度
            # 或者重复特征
            while len(features) < embedding_dim:
                features.append(0.0)
        elif len(features) > embedding_dim:
            # 截断或使用PCA降维
            features = features[:embedding_dim]
        
        return np.array(features[:embedding_dim])
        
    except Exception:
        return np.zeros(embedding_dim)

