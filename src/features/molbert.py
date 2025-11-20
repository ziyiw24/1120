"""
MolBERT (ChemBERTa) 特征提取
"""

import os
import numpy as np
import torch
from typing import List
from tqdm import tqdm

# 静音 tokenizers 并行警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

CHEMBERTA_MODEL = "seyonec/ChemBERTa-zinc-base-v1"


def generate_molbert_embedding(
    smiles_list: List[str],
    model_name: str = CHEMBERTA_MODEL,
    batch_size: int = 16,
    max_length: int = 128,
    pooling: str = "cls",
) -> np.ndarray:
    """
    使用 HuggingFace 的 ChemBERTa 提取分子 embedding
    
    参数:
        smiles_list: SMILES 字符串列表
        model_name: HuggingFace 模型名
        batch_size: batch 大小
        max_length: 最大序列长度
        pooling: 池化方式，"cls" 或 "mean"
    
    返回:
        numpy数组: (N, D) 的 embedding 矩阵
    """
    try:
        import transformers
        from transformers import AutoTokenizer, AutoModel
        
        # 静音 transformers 的各种 warning
        transformers.logging.set_verbosity_error()
    except ImportError:
        raise ImportError("需要安装 transformers 库: pip install transformers")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载 tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    # 批量提取 embedding
    embeddings = []
    emb_dim = None
    
    with torch.inference_mode():
        for i in tqdm(
            range(0, len(smiles_list), batch_size),
            desc="提取 MolBERT embedding",
        ):
            batch_smiles = smiles_list[i : i + batch_size]
            
            # 简单清洗：空/非字符串全部用 "C" 代替
            clean_smiles = [
                s.strip() if isinstance(s, str) and s.strip() else "C"
                for s in batch_smiles
            ]
            
            try:
                encoded = tokenizer(
                    clean_smiles,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)
                
                if pooling == "cls":
                    batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                elif pooling == "mean":
                    attention_mask = encoded["attention_mask"]
                    hidden_states = outputs.last_hidden_state
                    mask_expanded = (
                        attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
                    )
                    sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
                    sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                    batch_emb = (sum_embeddings / sum_mask).cpu().numpy()
                else:
                    # 默认退回 CLS
                    batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
                if emb_dim is None:
                    emb_dim = batch_emb.shape[1]
                
            except Exception as e:
                # 兜底：这一批逐个试；再失败则用 0 向量占位
                batch_emb_list = []
                for s in clean_smiles:
                    try:
                        enc_single = tokenizer(
                            s,
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                            return_tensors="pt",
                        )
                        enc_single = {k: v.to(device) for k, v in enc_single.items()}
                        out_single = model(**enc_single)
                        if pooling == "cls":
                            emb = out_single.last_hidden_state[:, 0, :].cpu().numpy()[0]
                        elif pooling == "mean":
                            attention_mask = enc_single["attention_mask"]
                            hidden_states = out_single.last_hidden_state
                            mask_expanded = (
                                attention_mask.unsqueeze(-1)
                                .expand(hidden_states.size())
                                .float()
                            )
                            sum_embeddings = torch.sum(
                                hidden_states * mask_expanded, dim=1
                            )
                            sum_mask = torch.clamp(
                                mask_expanded.sum(1), min=1e-9
                            )
                            emb = (sum_embeddings / sum_mask).cpu().numpy()[0]
                        else:
                            emb = out_single.last_hidden_state[:, 0, :].cpu().numpy()[0]
                        
                        batch_emb_list.append(emb)
                        if emb_dim is None:
                            emb_dim = emb.shape[0]
                    except Exception:
                        if emb_dim is None:
                            emb_dim = 768  # 一个合理的默认维度
                        batch_emb_list.append(np.zeros(emb_dim, dtype=np.float32))
                batch_emb = np.vstack(batch_emb_list)
            
            embeddings.append(batch_emb)
    
    X = np.vstack(embeddings)
    return X

