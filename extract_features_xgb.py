# -*- coding: UTF-8 -*-

import os
import json
import logging
import argparse
import numpy as np
import pandas as pd
import joblib
from copy import deepcopy
from tqdm import tqdm
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import StandardScaler
import warnings

logger = logging.getLogger(__name__)

BASES = ['A', 'T', 'C', 'G']

def clean_sequence(seq):
    return str(seq).upper().replace(" ", "").replace("\n", "").replace("\r", "").replace("\t", "")


def seq_to_ordinal(seq):
    mapping = {'A': 1, 'G': 2, 'T': 3, 'C': 4, 'B': 0}
    return np.array([mapping.get(base, 0) for base in seq], dtype=np.float32)


def extract_features_for_xgb(sequences, scaler):
    X_raw = np.array([seq_to_ordinal(s) for s in sequences])
    X_proc = scaler.transform(X_raw)
    return X_proc


def load_xgb_model(model_path):
    print(f"正在加载 XGBoost 模型: {model_path}")
    with open(model_path, 'rb') as f:
        model = joblib.load(f)
    return model


def compute_token_importance_xgb(model, scaler, sequence: str, max_len: int = 95):
    seq = clean_sequence(sequence)
    L = len(seq)

    feat_original = extract_features_for_xgb([seq], scaler)
    original_pred = model.predict(feat_original)[0]  

    importance_scores = np.zeros(L, dtype=np.float32)
    lfc_matrix = np.zeros((L, 4), dtype=np.float32)
    valid_positions = []

    mutated_seqs = []
    pos_idx_list = []
    base_idx_list = []

    for pos in range(L):
        original_base = seq[pos]
        if original_base not in BASES:
            continue
        valid_positions.append(pos)

        for k, new_base in enumerate(BASES):
            if new_base == original_base:
                lfc_matrix[pos, k] = 0.0
                continue
            mutated_seq = seq[:pos] + new_base + seq[pos+1:]
            mutated_seqs.append(mutated_seq)
            pos_idx_list.append(pos)
            base_idx_list.append(k)

    if len(mutated_seqs) > 0:
        feat_mutated = extract_features_for_xgb(mutated_seqs, scaler)
        mut_preds = model.predict(feat_mutated)

        for i in range(len(mut_preds)):
            p = pos_idx_list[i]
            b = base_idx_list[i]
            lfc_matrix[p, b] = mut_preds[i] - original_pred

    for pos in valid_positions:
        importance_scores[pos] = np.max(np.abs(lfc_matrix[pos]))

    valid_imp = importance_scores[valid_positions]
    top_k = min(20, len(valid_positions))
    if len(valid_positions) > 0:
        top_idx = np.argsort(valid_imp)[::-1][:top_k]
        top_positions = [valid_positions[i] for i in top_idx]
        top_scores = [float(valid_imp[i]) for i in top_idx]
    else:
        top_positions, top_scores = [], []

    return {
        'sequence_str': seq,
        'importance_scores': importance_scores,
        'lfc_matrix': lfc_matrix,
        'top_positions': top_positions,
        'top_scores': top_scores,
        'valid_positions': valid_positions,
        'original_prediction': original_pred,
    }


def extract_mutation_features(args, model, scaler, num_samples=100, max_len=95):
    seqs = []
    for sheet in args.sheets:
        df = pd.read_excel(args.data_file, sheet_name=sheet)
        for s in df['Sequence'].tolist():
            s = str(s).strip().upper()
            if not s or s.startswith('PROMOTER'):
                continue
            if set(s) - set('ATCGN'):
                continue
            seqs.append(clean_sequence(s))
            if len(seqs) >= num_samples:
                break
        if len(seqs) >= num_samples:
            break

    logger.info(f"共读取 {len(seqs)} 条序列用于突变分析")
    print(f"共读取 {len(seqs)} 条序列用于突变分析")

    results = []
    all_importance = []
    all_lfc_matrices = []

    for idx, seq in enumerate(tqdm(seqs, desc="Mutation analysis")):
        res = compute_token_importance_xgb(model, scaler, seq, max_len=max_len)
        all_importance.append(res['importance_scores'])
        all_lfc_matrices.append(res['lfc_matrix'])
        results.append({
            'index': idx,
            'sequence': seq,
            'prediction': float(res['original_prediction']),
            'importance_scores': res['importance_scores'].tolist(),
            'lfc_matrix': res['lfc_matrix'].tolist(),
            'top_positions_agro': res['top_positions'],
            'top_scores_agro': res['top_scores'],
        })

    max_L = max(a.shape[0] for a in all_importance)
    padded_imp = np.zeros((len(all_importance), max_L), dtype=np.float32)
    for i, a in enumerate(all_importance):
        padded_imp[i, :len(a)] = a

    padded_lfc = np.zeros((len(all_lfc_matrices), max_L, 4), dtype=np.float32)
    for i, m in enumerate(all_lfc_matrices):
        padded_lfc[i, :m.shape[0], :] = m

    mutation_dir = args.output_dir
    os.makedirs(mutation_dir, exist_ok=True)

    with open(os.path.join(mutation_dir, 'extracted_features.json'), 'w') as f:
        json.dump(results, f, indent=2)

    np.save(os.path.join(mutation_dir, 'importance_matrix.npy'), padded_imp)
    np.save(os.path.join(mutation_dir, 'lfc_matrix.npy'), padded_lfc)
    np.save(os.path.join(mutation_dir, 'lfc_mean.npy'), padded_lfc.mean(axis=0))
    np.save(os.path.join(mutation_dir, 'lfc_std.npy'), padded_lfc.std(axis=0))

    plot_mutation_analysis(args, padded_imp, padded_lfc, results)

    return {
        'samples': results,
        'importance_matrix': padded_imp,
        'lfc_matrix': padded_lfc,
        'num_samples': len(results),
    }


def find_high_importance_region(importance_matrix, window_size=20):
    mean_imp = importance_matrix.mean(axis=0)
    L = len(mean_imp)
    
    if L <= window_size:
        return 0, L - 1

    best_start = 0
    best_end = window_size
    max_sum = -1

    for start in range(L - window_size + 1):
        end = start + window_size
        window_sum = np.sum(mean_imp[start:end])
        
        if window_sum > max_sum:
            max_sum = window_sum
            best_start = start
            best_end = end - 1  

    return int(best_start), int(best_end)


def get_consensus_motif(lfc_matrix, start_idx, end_idx):
    bases = ['A', 'T', 'C', 'G']
    motif = ""
    region_lfc = lfc_matrix[:, start_idx:end_idx+1, :] 
    mean_region_lfc = region_lfc.mean(axis=0) 
    for pos_lfc in mean_region_lfc:
        best_base_idx = np.argmax(pos_lfc)
        motif += bases[best_base_idx]
    return motif


def plot_mutation_analysis(args, importance_matrix, lfc_matrix, sample_results):
    plot_dir = args.output_dir
    os.makedirs(plot_dir, exist_ok=True)

    base_names = ['A', 'T', 'C', 'G']
    colors = {'A': 'red', 'T': 'blue', 'C': 'green', 'G': 'orange'}

    fig, ax = plt.subplots(figsize=(14, 5))
    mean_imp = importance_matrix.mean(axis=0)
    std_imp = importance_matrix.std(axis=0)
    pos = np.arange(len(mean_imp))
    ax.plot(pos, mean_imp, 'b-', lw=2, label='Mean Importance')
    ax.fill_between(pos, mean_imp - std_imp, mean_imp + std_imp, alpha=0.3, color='blue')
    ax.set_xlabel('Position (base index)')
    ax.set_ylabel('Importance (max |LFC|)')
    ax.set_title('XGBoost Token Importance (mutation-based)')  
    ax.legend(); ax.grid(True, alpha=0.3)

    start_idx, end_idx = find_high_importance_region(importance_matrix, window_size=20)
    ax.axvspan(start_idx, end_idx, color='red', alpha=0.1, label=f'High Importance ({start_idx}-{end_idx})')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, '1_importance_curve.png'), dpi=300)
    plt.close()

    mean_lfc = lfc_matrix.mean(axis=0)
    std_lfc = lfc_matrix.std(axis=0)
    T = mean_lfc.shape[0]
    pos = np.arange(T)
    fig, ax = plt.subplots(figsize=(14, 6))
    for k, name in enumerate(base_names):
        ax.plot(pos, mean_lfc[:, k], color=colors[name], lw=2, label=name,
                marker='o', markersize=2, alpha=0.8)
        ax.fill_between(pos, mean_lfc[:, k]-std_lfc[:, k],
                        mean_lfc[:, k]+std_lfc[:, k], color=colors[name], alpha=0.15)
    ax.axhline(0, color='gray', ls='--', lw=1)
    ax.set_xlabel('Position (base index)')
    ax.set_ylabel('LFC (mutated - original)')
    ax.set_title('Base Substitution LFC per Position')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, '2_lfc_per_base_lines.png'), dpi=300)
    plt.close()

    if sample_results:
        all_top = []
        for s in sample_results:
            all_top.extend(s['top_positions_agro'])
        if all_top:
            seq_len = max(all_top) + 1
            counts = np.bincount(all_top, minlength=seq_len)
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.bar(range(seq_len), counts, color='blue', alpha=0.6)
            ax.set_xlabel('Position')
            ax.set_ylabel('Frequency in Top-20')
            ax.set_title('Most Important Positions (XGBoost)')
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, '3_top_positions_distribution.png'), dpi=300)
            plt.close()

    start_idx, end_idx = find_high_importance_region(importance_matrix, window_size=20)
    motif_str = get_consensus_motif(lfc_matrix, start_idx, end_idx)
    
    pos_region = np.arange(start_idx, end_idx + 1)
    mean_lfc_region = mean_lfc[start_idx:end_idx+1, :]
    std_lfc_region = std_lfc[start_idx:end_idx+1, :]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, name in enumerate(base_names):
        ax.plot(pos_region, mean_lfc_region[:, k], color=colors[name], lw=2, label=name,
                marker='o', markersize=3, alpha=0.8)
        ax.fill_between(pos_region, 
                        mean_lfc_region[:, k]-std_lfc_region[:, k],
                        mean_lfc_region[:, k]+std_lfc_region[:, k], 
                        color=colors[name], alpha=0.15)
        
    ax.axhline(0, color='gray', ls='--', lw=1)
    ax.set_xlabel('Position (base index)')
    ax.set_ylabel('LFC (mutated - original)')
    ax.set_title(f'High Importance Region ({start_idx}-{end_idx} bp)\nConsensus Motif: {motif_str}', fontsize=12, fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, '4_high_importance_region.png'), dpi=300)
    plt.close()

    logger.info(f"图已保存到: {plot_dir}，高重要性区间: {start_idx}-{end_idx}，Motif: {motif_str}")


def load_5fold_data(excel_path):
    folds = []
    for i in range(1, 6):
        df = pd.read_excel(excel_path, sheet_name=f'promoter_part{i}')
        sequences = []
        y = []
        for _, row in df.iterrows():
            sequences.append(str(row['Sequence']).strip().upper())
            y.append(math.log10(float(row['Average GFP expression'])))
        folds.append((None, sequences, np.array(y)))
    return folds, None


# ---------- argparse ----------
def decomposeArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=str, default="data/95bp_数据集合并.xlsx")
    parser.add_argument("--output_dir", type=str, default="predict/ISM_results_XGB")
    parser.add_argument("--max_len", type=int, default=95)
    parser.add_argument("--num_samples", type=int, default=10000)
    return parser.parse_args()


def main():
    args = decomposeArgs()
    os.makedirs(args.output_dir, exist_ok=True)

    all_sheets = ['promoter_part1', 'promoter_part2', 'promoter_part3',
                  'promoter_part4', 'promoter_part5']

    for fold_idx, test_sheet in enumerate(all_sheets, start=1):
        model_path = f"ML/train_val_model_fold_{fold_idx}.pkl"
        
        if not os.path.exists(model_path):
            print(f"[skip] fold{fold_idx} 模型不存在: {model_path}")
            continue

        print(f"\n{'='*60}\nFold {fold_idx}: {model_path}\n{'='*60}")

        model = load_xgb_model(model_path)

        print("正在重新拟合 StandardScaler 以匹配训练环境...")
        folds, _ = load_5fold_data(args.data_file)
        
        train_seq = []
        for j in range(5):
            if j != (fold_idx - 1):
                _, seqs, _ = folds[j]
                train_seq.extend(seqs)
                
        X_train_raw = np.array([seq_to_ordinal(s) for s in train_seq])
        scaler = StandardScaler().fit(X_train_raw)

        args_fold = deepcopy(args)
        args_fold.output_dir = os.path.join(args.output_dir, f"fold{fold_idx}_{test_sheet}")
        args_fold.sheets = [test_sheet]
        os.makedirs(args_fold.output_dir, exist_ok=True)

        extract_mutation_features(
            args_fold, model, scaler,
            num_samples=args.num_samples,
            max_len=args.max_len,
        )

        del model, scaler

    print("\n五折碱基替换分析全部完成")


if __name__ == "__main__":
    main()