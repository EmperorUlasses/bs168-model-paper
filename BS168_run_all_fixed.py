#!/usr/bin/env python

import argparse, os, math, warnings, sys
import numpy as np
import pandas as pd
import joblib, shutil
from copy import deepcopy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from scipy import optimize
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = SCRIPT_DIR
FOLD_EXCEL = os.path.join(SCRIPT_DIR, 'data', '95bp_数据集合并.xlsx')



# --- K-mer ---
def seq2kmer_freq(seq, k=3, all_kmers=None):
    kmers = [''.join(seq[i:i+k]) for i in range(len(seq) - k + 1)]
    freq = {}
    for mer in kmers:
        freq[mer] = freq.get(mer, 0) + 1
    total = len(kmers) if kmers else 1
    for mer in freq:
        freq[mer] /= total
    if all_kmers is not None:
        return np.array([freq.get(mer, 0.0) for mer in all_kmers], dtype=np.float32)
    else:
        return freq

def get_all_kmers(sequences, k=3):
    kmers_set = set()
    for seq in sequences:
        for i in range(len(seq) - k + 1):
            kmers_set.add(seq[i:i+k])
    return sorted(list(kmers_set))

# --- One-hot ---
def sequences_to_onehot(sequences, encoder):
    encoded_sequences = []
    for seq in sequences:
        encoded_seq = encoder.transform([[base] for base in seq])
        encoded_sequences.append(encoded_seq.toarray().flatten())
    return np.array(encoded_sequences)

# --- Ordinal ---
def seq_to_ordinal(seq):
    mapping = {'A': 1, 'G': 2, 'T': 3, 'C': 4, 'B': 0}
    return np.array([mapping.get(base, 0) for base in seq], dtype=np.float32)


def load_5fold_data(excel_path):
    folds = []
    all_sequences = []
    for i in range(1, 6):
        df = pd.read_excel(excel_path, sheet_name=f'promoter_part{i}')
        sem_ids = []
        sequences = []
        y = []
        for _, row in df.iterrows():
            sem_ids.append(row['SEM ID'])
            sequences.append(str(row['Sequence']).strip().upper())
            y.append(math.log10(float(row['Average GFP expression'])))
        folds.append((np.array(sem_ids), sequences, np.array(y)))
        all_sequences.extend(sequences)
        print(f"  part{i}: {len(y)} samples")
    return folds, all_sequences

def load_test_data(excel_path, sheet_name='promoter_sampled_1000', has_true=True):
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    seq_col = None
    for col in df.columns:
        if 'sequence' in col.lower():
            seq_col = col
            break
    if seq_col is None:
        raise ValueError("Cannot find sequence column")

    true_col = None
    for col in df.columns:
        if 'mean' in col.lower() or 'gfp' in col.lower() or 'expression' in col.lower():
            true_col = col
            break

    test_ids = df.iloc[:, 0].values
    test_seqs = [str(s).strip().upper() for s in df[seq_col]]

    if true_col is not None and has_true:
        y_true = np.array([math.log10(float(v)) for v in df[true_col]])
        print(f"Test set has truth column '{true_col}', n={len(y_true)}")
        return test_ids, test_seqs, y_true
    else:
        print("Test set has no truth values, prediction only")
        return test_ids, test_seqs, None


def f_1(x, A, B):
    return A * x + B

def plot_predictions(y_true, y_pred, title, xlabel, ylabel, output_path):
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    if len(y_true) == 0:
        print(f"  Warning: no valid data, skip {output_path}")
        return

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    pearson, _ = pearsonr(y_true, y_pred)
    spearman, _ = spearmanr(y_true, y_pred)

    plt.rc('font', family='Times New Roman')
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_true, y_pred, s=30, c='steelblue', alpha=0.7, edgecolors='white', linewidth=0.5,
               label=f'Test (R2={r2:.2f}, MAE={mae:.4f})')

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, label='y = x (Ideal)', alpha=0.7)

    try:
        slope, intercept = np.polyfit(y_true, y_pred, 1)
        x_fit = np.linspace(min_val, max_val, 100)
        y_fit = slope * x_fit + intercept
        ax.plot(x_fit, y_fit, 'r-', linewidth=2, label=f'Fit: y={slope:.2f}x+{intercept:.2f}')
    except:
        pass

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=True)
    ax.grid(True, alpha=0.3)
    margin = 0.1 * (max_val - min_val) if max_val > min_val else 0.5
    ax.set_xlim([min_val - margin, max_val + margin])
    ax.set_ylim([min_val - margin, max_val + margin])
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Chart saved: {output_path}")


def build_model_configs():
    """返回 {(model, encoding): config} 字典 —— 固定参数版，无 param_grid / search 字段"""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.svm import SVR
    import xgboost as xgb

    configs = {}

    # --- GBDT ---
    gbdt_cfg = {
        'estimator': GradientBoostingRegressor(
            n_estimators=60, max_depth=3, learning_rate=0.05,
            subsample=0.7, min_samples_leaf=10, random_state=0
        ),
        'need_ravel': False,
        'model_name': 'GBDT',
    }
    for enc in ['kmer', 'onehot', 'ordinal']:
        configs[('gbdt', enc)] = deepcopy(gbdt_cfg)

    # --- PLS ---
    pls_cfg = {
        'estimator': PLSRegression(n_components=3, max_iter=500),
        'need_ravel': True,
        'model_name': 'PLS',
    }
    for enc in ['kmer', 'onehot', 'ordinal']:
        configs[('pls', enc)] = deepcopy(pls_cfg)

    # --- SVR ---
    svr_cfg = {
        'estimator': SVR(kernel='rbf', C=0.045, gamma='scale', epsilon=0.18),
        'need_ravel': False,
        'model_name': 'SVR',
    }
    for enc in ['kmer', 'onehot', 'ordinal']:
        configs[('svr', enc)] = deepcopy(svr_cfg)

    # --- RF ---
    rf_cfg = {
        'estimator': RandomForestRegressor(
            n_estimators=150, max_depth=4, min_samples_leaf=60,
            random_state=0, n_jobs=-2
        ),
        'need_ravel': False,
        'model_name': 'RF',
    }
    for enc in ['kmer', 'onehot', 'ordinal']:
        configs[('rf', enc)] = deepcopy(rf_cfg)

    # --- XgBoost ---
    xgb_cfg = {
        'estimator': xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=600,
            max_depth=2,             
            learning_rate=0.04,
            subsample=0.75,          
            colsample_bytree=0.8,    
            reg_alpha=0.0,           # L1
            reg_lambda=1.0,          # L2
            min_child_weight=3,      
            gamma=0.0,               
            n_jobs=-2, random_state=0,
        ),
        'need_ravel': False,
        'model_name': 'XgBoost',
    }
    for enc in ['kmer', 'onehot', 'ordinal']:
        configs[('xgboost', enc)] = deepcopy(xgb_cfg)

    return configs


def run_experiment(model_key, encoding, configs):
    key = (model_key, encoding)
    if key not in configs:
        print(f"  [SKIP] Invalid combination: {key}")
        return

    cfg = configs[key]
    model_name = cfg['model_name']
    label = f"{model_name}_{encoding}"

    base_output_dir = os.path.join(PROJECT_DIR, encoding)
    fold_name = f'{model_name}_{encoding}_5fold'
    dataset_dir = os.path.join(base_output_dir, fold_name, '1.数据集')
    code_dir = os.path.join(base_output_dir, fold_name, '2.代码')
    train_val_dir = os.path.join(base_output_dir, fold_name, '3.输出结果', 'train_val')
    test_dir = os.path.join(base_output_dir, fold_name, '3.输出结果', 'test')
    for d in [dataset_dir, code_dir, train_val_dir, test_dir]:
        os.makedirs(d, exist_ok=True)

    if os.path.exists(FOLD_EXCEL):
        shutil.copy2(FOLD_EXCEL, os.path.join(dataset_dir, os.path.basename(FOLD_EXCEL)))
    this_script = os.path.abspath(__file__)
    if os.path.exists(this_script):
        shutil.copy2(this_script, os.path.join(code_dir, os.path.basename(this_script)))

    print("\n" + "=" * 60)
    print(f"  {label}  Start (fixed params, no search)")
    print("=" * 60)

    print("\nPhase 1/3: Loading 5-fold training data...")
    folds, all_sequences = load_5fold_data(FOLD_EXCEL)
    total_samples = sum(len(f[2]) for f in folds)
    print(f"Data loaded: {total_samples} samples, 5 folds")

    print("\nPhase 2/3: Loading test set...")
    test_ids, test_seqs, test_y_true = load_test_data(FOLD_EXCEL)

    if encoding == 'kmer':
        k = 3
        all_kmers = get_all_kmers(all_sequences, k)
        print(f"Total k-mer features: {len(all_kmers)}")

        def encode_train(seqs):
            return np.array([seq2kmer_freq(s, k, all_kmers) for s in seqs])

        def encode_test(seqs):
            return np.array([seq2kmer_freq(s, k, all_kmers) for s in seqs])

        use_pca = False
        onehot_need_scaler = False  # dummy

    elif encoding == 'onehot':
        all_seqs_for_fit = all_sequences + test_seqs
        base_samples = [[base] for seq in all_seqs_for_fit for base in seq]
        onehot_encoder = OneHotEncoder(categories='auto', handle_unknown='ignore')
        onehot_encoder.fit(base_samples)
        print(f"OneHotEncoder categories: {onehot_encoder.categories_[0].tolist()}")

        def encode_train(seqs):
            return sequences_to_onehot(seqs, onehot_encoder)

        def encode_test(seqs):
            return sequences_to_onehot(seqs, onehot_encoder)

        use_pca = True
        onehot_need_scaler = (model_key == 'svr')

    elif encoding == 'ordinal':
        def encode_train(seqs):
            return np.array([seq_to_ordinal(s) for s in seqs])

        def encode_test(seqs):
            return np.array([seq_to_ordinal(s) for s in seqs])

        use_pca = False
        onehot_need_scaler = False  # dummy

    X_test_raw = encode_test(test_seqs)

    fold_metrics = []
    all_pred_dfs = []
    all_test_preds_log = []
    all_test_preds_orig = []
    fold_test_r2_list = []

    for fold_idx in range(5):
        print(f"\n{'='*50}")
        print(f"Fold {fold_idx+1} (validation: part{fold_idx+1})")

        # 划分 train/val
        val_sem, val_seq, y_val = folds[fold_idx]
        train_seq = []
        train_sem_parts = []
        y_train_parts = []
        for j in range(5):
            if j != fold_idx:
                s, seqs, ys = folds[j]
                train_sem_parts.append(s)
                train_seq.extend(seqs)
                y_train_parts.append(ys)

        y_train = np.concatenate(y_train_parts)
        sem_train = np.concatenate(train_sem_parts)

        X_train_raw = encode_train(train_seq)
        X_val_raw = encode_train(val_seq)
        X_test_now = X_test_raw  # reference without transform yet

        if encoding == 'onehot':
            print(f"  one-hot dim: {X_train_raw.shape[1]}")

        if use_pca:
            pca = PCA(n_components=0.95)
            X_train_proc = pca.fit_transform(X_train_raw)
            X_val_proc = pca.transform(X_val_raw)
            X_test_proc = pca.transform(X_test_now)
            print(f"  PCA reduced dim: {X_train_proc.shape[1]}")

            # SVR one-hot: StandardScaler after PCA
            if onehot_need_scaler:
                scaler = StandardScaler()
                X_train_proc = scaler.fit_transform(X_train_proc)
                X_val_proc = scaler.transform(X_val_proc)
                X_test_proc = scaler.transform(X_test_proc)
        else:
            # K-mer / Ordinal: StandardScaler
            scaler = StandardScaler()
            X_train_proc = scaler.fit_transform(X_train_raw)
            X_val_proc = scaler.transform(X_val_raw)
            X_test_proc = scaler.transform(X_test_now)

        best_model = deepcopy(cfg['estimator'])
        best_model.fit(X_train_proc, y_train)

        pred_train_raw = best_model.predict(X_train_proc)
        pred_val_raw = best_model.predict(X_val_proc)

        if cfg['need_ravel']:
            pred_train = pred_train_raw.ravel()
            pred_val = pred_val_raw.ravel()
        else:
            pred_train = pred_train_raw
            pred_val = pred_val_raw

        r2_train = r2_score(y_train, pred_train)
        r2_val = r2_score(y_val, pred_val)
        mae_val = mean_absolute_error(y_val, pred_val)
        rmse_val = np.sqrt(mean_squared_error(y_val, pred_val))
        pearson_val, _ = pearsonr(y_val, pred_val)
        spearman_val, _ = spearmanr(y_val, pred_val)
        print(f"  Val R2: {r2_val:.4f}, Train R2: {r2_train:.4f}")

        fold_metrics.append({
            'fold': fold_idx+1, 'val_r2': r2_val, 'val_mae': mae_val,
            'val_rmse': rmse_val, 'val_pearson': pearson_val,
            'val_spearman': spearman_val, 'train_r2': r2_train
        })

        y_test_log = best_model.predict(X_test_proc)
        if cfg['need_ravel']:
            y_test_log = y_test_log.ravel()
        y_test_orig = np.power(10, y_test_log)

        all_test_preds_log.append(y_test_log)
        all_test_preds_orig.append(y_test_orig)

        if test_y_true is not None:
            r2_test_i = r2_score(test_y_true, y_test_log)
            fold_test_r2_list.append(r2_test_i)
            pearson_test_i, _ = pearsonr(test_y_true, y_test_log)
            spearman_test_i, _ = spearmanr(test_y_true, y_test_log)
            print(f"  --> Test set (fold {fold_idx+1}): R2={r2_test_i:.4f}, "
                  f"Pearson={pearson_test_i:.4f}, Spearman={spearman_test_i:.4f}")

            plot_predictions(
                y_true=test_y_true, y_pred=y_test_log,
                title=f'{model_name} Fold {fold_idx+1}',
                xlabel='Measured log10(GFP)', ylabel='Predicted log10(GFP)',
                output_path=os.path.join(test_dir, f'test_scatter_fold{fold_idx+1}_log.png')
            )

        model_file = os.path.join(train_val_dir, f'train_val_model_fold_{fold_idx+1}.pkl')
        joblib.dump(best_model, model_file)
        print(f"  Model saved: {model_file}")

        plt.rc('font', family='Times New Roman')
        fig, ax = plt.subplots(figsize=(8, 7))
        min_v = min(np.min(y_train), np.min(y_val))
        max_v = max(np.max(y_train), np.max(y_val))

        try:
            A1, B1 = optimize.curve_fit(f_1, y_val, pred_val)[0]
            x_fit = np.linspace(min_v, max_v, 100)
            y_fit = A1 * x_fit + B1
            fit_label = f'Fit: y={A1:.2f}x+{B1:.2f}'
        except:
            fit_label = None

        ax.scatter(y_train, pred_train, s=10, c='pink', marker='o', label=f'Train (R2={r2_train:.2f})')
        ax.scatter(y_val, pred_val, s=10, c='blue', marker='x', label=f'Val (R2={r2_val:.2f}, MAE={mae_val:.4f})')
        if fit_label:
            ax.plot(x_fit, y_fit, c='green', linewidth=2, label=fit_label)

        ax.set_title(f'{model_name} Fold {fold_idx+1}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Measured log10(GFP)', fontsize=12)
        ax.set_ylabel('Predicted log10(GFP)', fontsize=12)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=True)
        ax.grid(True, alpha=0.3)
        margin = 0.1 * (max_v - min_v) if max_v > min_v else 0.5
        ax.set_xlim([min_v - margin, max_v + margin])
        ax.set_ylim([min_v - margin, max_v + margin])
        ax.set_aspect('equal', adjustable='box')
        plt.tight_layout()
        plt.savefig(os.path.join(train_val_dir, f'train_val_scatter_fold_{fold_idx+1}.png'), dpi=300, bbox_inches='tight')
        plt.close('all')

        df_fold = pd.DataFrame({
            'SEM_ID': np.concatenate([sem_train, val_sem]),
            'y_true': np.concatenate([y_train, y_val]),
            'y_pred': np.concatenate([pred_train, pred_val]),
            'set_type': ['Train']*len(y_train) + ['Validation']*len(y_val)
        })
        all_pred_dfs.append(df_fold)

    val_cols = ['val_r2', 'val_mae', 'val_rmse', 'val_pearson', 'val_spearman']
    fold_df_val = pd.DataFrame({
        'fold': [m['fold'] for m in fold_metrics],
        'val_r2': [m['val_r2'] for m in fold_metrics],
        'val_mae': [m['val_mae'] for m in fold_metrics],
        'val_rmse': [m['val_rmse'] for m in fold_metrics],
        'val_pearson': [m['val_pearson'] for m in fold_metrics],
        'val_spearman': [m['val_spearman'] for m in fold_metrics],
        'train_r2': [m['train_r2'] for m in fold_metrics]
    })
    mean_vals = fold_df_val[val_cols].mean()
    sd_r2_internal = fold_df_val['val_r2'].std(ddof=1)
    train_r2_mean = fold_df_val['train_r2'].mean()
    sd_train = fold_df_val['train_r2'].std(ddof=1)

    mean_row = {'fold': 'Mean'}
    for col in val_cols:
        mean_row[col] = mean_vals[col]
    mean_row['train_r2'] = train_r2_mean
    sd_row = {'fold': 'SD_R2', 'val_r2': sd_r2_internal, 'train_r2': sd_train}
    for col in ['val_mae', 'val_rmse', 'val_pearson', 'val_spearman']:
        sd_row[col] = np.nan
    summary_df = pd.concat([fold_df_val, pd.DataFrame([mean_row]), pd.DataFrame([sd_row])], ignore_index=True)

    pred_all_file = os.path.join(train_val_dir, 'train_val_predictions.xlsx')
    with pd.ExcelWriter(pred_all_file, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        for i, df in enumerate(all_pred_dfs):
            df_train = df[df['set_type'] == 'Train'].reset_index(drop=True)
            df_val = df[df['set_type'] == 'Validation'].reset_index(drop=True)
            df_train.to_excel(writer, sheet_name=f'Fold{i+1}-train', index=False)
            df_val.to_excel(writer, sheet_name=f'Fold{i+1}-validation', index=False)
    print(f"\nInternal CV results saved: {pred_all_file}")

    print("\n" + "=" * 60)
    print("[5-fold Internal CV Summary]")
    print(f"  Mean Val R2   : {mean_vals['val_r2']:.4f} (+/-{sd_r2_internal:.4f})")
    print(f"  Mean Val MAE  : {mean_vals['val_mae']:.4f}")
    print(f"  Mean Val RMSE : {mean_vals['val_rmse']:.4f}")
    print(f"  Mean Val Pearson: {mean_vals['val_pearson']:.4f}")
    print(f"  Mean Val Spearman: {mean_vals['val_spearman']:.4f}")
    print(f"  Per-fold Val R2: {fold_df_val['val_r2'].values}")

    print("\nPhase 3/3: Independent test set evaluation...")

    if test_y_true is not None and len(all_test_preds_log) > 0:
        avg_pred_log = np.mean(all_test_preds_log, axis=0)

        r2_avg = r2_score(test_y_true, avg_pred_log)
        mae_avg = mean_absolute_error(test_y_true, avg_pred_log)
        rmse_avg = np.sqrt(mean_squared_error(test_y_true, avg_pred_log))
        pearson_avg, _ = pearsonr(test_y_true, avg_pred_log)
        spearman_avg, _ = spearmanr(test_y_true, avg_pred_log)
        sd_r2_test = np.std(fold_test_r2_list) if len(fold_test_r2_list) > 1 else 0.0

        test_metric_cols = ['R2', 'MAE', 'RMSE', 'Pearson', 'Spearman']
        test_fold_df = pd.DataFrame({
            'fold': [f'Fold{i+1}' for i in range(len(all_test_preds_log))],
            'R2': [r2_score(test_y_true, all_test_preds_log[i]) for i in range(len(all_test_preds_log))],
            'MAE': [mean_absolute_error(test_y_true, all_test_preds_log[i]) for i in range(len(all_test_preds_log))],
            'RMSE': [np.sqrt(mean_squared_error(test_y_true, all_test_preds_log[i])) for i in range(len(all_test_preds_log))],
            'Pearson': [pearsonr(test_y_true, all_test_preds_log[i])[0] for i in range(len(all_test_preds_log))],
            'Spearman': [spearmanr(test_y_true, all_test_preds_log[i])[0] for i in range(len(all_test_preds_log))],
        })
        tm = test_fold_df[test_metric_cols].mean()
        sd_r2_test_summary = test_fold_df['R2'].std(ddof=1)
        mean_row = {'fold': 'Mean'}
        for col in test_metric_cols:
            mean_row[col] = tm[col]
        sd_row = {'fold': 'SD_R2', 'R2': sd_r2_test_summary}
        for col in ['MAE', 'RMSE', 'Pearson', 'Spearman']:
            sd_row[col] = np.nan
        ts_summary = pd.concat([test_fold_df, pd.DataFrame([mean_row]), pd.DataFrame([sd_row])], ignore_index=True)

        test_output_excel = os.path.join(test_dir, 'test_results.xlsx')
        with pd.ExcelWriter(test_output_excel, engine='openpyxl') as writer:
            ts_summary.to_excel(writer, sheet_name='Summary', index=False)
            for i in range(len(all_test_preds_log)):
                df_fold = pd.DataFrame({
                    'ID': test_ids, 'y_true': test_y_true, 'y_pred': all_test_preds_log[i]
                })
                df_fold.to_excel(writer, sheet_name=f'Fold{i+1}', index=False)
        print(f"Test results saved: {test_output_excel}")

        print("\n[Independent Test Set Metrics (avg prediction, log space)]")
        print(f"  R2 = {r2_avg:.4f}, SD_R2 = {sd_r2_test:.4f}")
        print(f"  MAE = {mae_avg:.4f}, RMSE = {rmse_avg:.4f}")
        print(f"  Pearson = {pearson_avg:.4f}, Spearman = {spearman_avg:.4f}")
        print(f"  Per-fold Test R2: {fold_test_r2_list}")
    else:
        print("Test set has no truth values or prediction failed, skip evaluation.")

    print("\n" + "=" * 60)
    print(f"  {label}  Complete!")

    return {
        'model': model_key, 'encoding': encoding,
        'val_r2_mean': mean_vals['val_r2'], 'val_r2_sd': sd_r2_internal,
        'test_r2': r2_avg if test_y_true is not None else None,
        'test_r2_sd': sd_r2_test if test_y_true is not None else None,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fixed-param 5-fold CV - 5 models x 3 encodings (no search)')
    parser.add_argument('--model', type=str, default=None,
                        choices=['gbdt', 'pls', 'svr', 'rf', 'xgboost'],
                        help='Model (default: all 5)')
    parser.add_argument('--encoding', type=str, default=None,
                        choices=['kmer', 'onehot', 'ordinal'],
                        help='Encoding (default: all 3)')
    args = parser.parse_args()

    models = [args.model] if args.model else ['gbdt', 'pls', 'svr', 'rf', 'xgboost']
    encodings = [args.encoding] if args.encoding else ['kmer', 'onehot', 'ordinal']

    total = len(models) * len(encodings)
    print(f"\n{'#' * 60}")
    print(f"#  Will run {total} experiments (fixed params, no search)")
    print(f"#  Models: {models}")
    print(f"#  Encodings: {encodings}")
    print(f"{'#' * 60}")

    configs = build_model_configs()
    all_results = []

    for model in models:
        for enc in encodings:
            result = run_experiment(model, enc, configs)
            if result is not None:
                all_results.append(result)

    print(f"\n{'#' * 60}")
    print(f"#  All {len(all_results)} experiments complete!")
    print(f"{'#' * 60}")
    if all_results:
        summary_rows = []
        for r in all_results:
            summary_rows.append({
                'Model': r['model'].upper(),
                'Encoding': r['encoding'],
                'Val_R2_mean': round(r['val_r2_mean'], 4),
                'Val_R2_SD': round(r['val_r2_sd'], 4),
                'Test_R2': round(r['test_r2'], 4) if r['test_r2'] else None,
                'Test_R2_SD': round(r['test_r2_sd'], 4) if r['test_r2_sd'] else None,
            })
        df_all = pd.DataFrame(summary_rows)
        print("\n" + df_all.to_string(index=False))
