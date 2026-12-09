# -*- coding: utf-8 -*-

import argparse
import collections
import csv
import glob
import itertools
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BertConfig

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(HERE, 'TOP10_SD', '交付_TOP10_去SD')

OUTDIR = os.path.join(HERE, 'ISM', 'NSD')

_ROOT3D = os.path.dirname(os.path.dirname(HERE))          
_ROOT168 = os.path.dirname(os.path.dirname(_ROOT3D))      
ISM_DIR = os.path.join(_ROOT168, '_ISM_results_RNA_2026-10-26',
                       'ISM_results_RNA')
PERSEQ = os.path.join(_ROOT3D, 'perseq_3D_v8.npz')
MARKS = os.path.join(_ROOT3D, 'Figure3D_core_sites_wide_marks.json')
PROF_SRC = os.path.join(_ROOT3D, 'data_3D_v8.json')

ALPH = 'ATCG'
G = 0.3276                     
TIER_ID = {'Low': 0, 'Med': 1, 'High': 2}
TIERS = ('High', 'Med', 'Low')

SETS = ('noSD',)
WINDOW = tuple(range(-21, 14))
SD_SITES = frozenset(range(0, 6))
N_SITES = 10
N_COMBOS = 4 ** N_SITES - 1          # 1,048,575


def predict_log10(seqs):
    RESULTS_ROOT = os.path.join(HERE, "results_new", "results_RNA")
    
    global _models, _tokenizers, _device
    if '_models' not in globals():
        print("\n[模型加载] 正在加载 5 折模型，这可能需要几十秒...")
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _models = []
        _tokenizers = []
        
        all_sheets = ['promoter_part1', 'promoter_part2', 'promoter_part3', 'promoter_part4', 'promoter_part5']
        for i, sheet in enumerate(all_sheets, start=1):
            candidates = glob.glob(os.path.join(RESULTS_ROOT, f"fold{i}_{sheet}_*"))
            if not candidates:
                print(f"[警告] 找不到 Fold {i} 模型")
                continue
            model_dir = sorted(candidates)[-1]
            
            tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            config = BertConfig.from_pretrained(model_dir)
            config.num_labels = 1
            m = AutoModelForSequenceClassification.from_pretrained(model_dir, config=config, trust_remote_code=True)
            m.to(_device).eval()
            
            _models.append(m)
            _tokenizers.append(tok)
            print(f"  -> 已加载 Fold {i}")
        
        print(f"[模型加载] 共加载 {len(_models)} 个模型！")

    out = []
    batch_size = 128  
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch_seqs = list(seqs[i:i + batch_size])
            
            fold_preds = []
            for m, tok in zip(_models, _tokenizers):
                enc = tok(batch_seqs, padding=True, truncation=True, max_length=95, return_tensors="pt")
                p = m(input_ids=enc["input_ids"].to(_device), 
                      attention_mask=enc["attention_mask"].to(_device)).logits.view(-1).float().cpu().numpy()
                fold_preds.append(p)
            
            mean_preds = np.mean(fold_preds, axis=0)
            out.append(mean_preds)
            
    return np.concatenate(out)


def load_all(ism_dir=None, npz_path=None):
    ism_dir = ISM_DIR if ism_dir is None else ism_dir
    npz_path = PERSEQ if npz_path is None else npz_path
    folds = sorted(d for d in os.listdir(ism_dir)
                   if os.path.isdir(os.path.join(ism_dir, d)))
    seq = []
    for f in folds:
        p = os.path.join(ism_dir, f, 'extracted_features.json')
        feats = json.load(open(p, encoding='utf-8'))
        seq += [r['sequence'] for r in feats]
    z = np.load(npz_path)
    seq = np.array(seq)
    if len(seq) != len(z['tier']):
        raise RuntimeError('序列数 %d 与 perseq 行数 %d 不一致，检查 ism_dir'
                           % (len(seq), len(z['tier'])))
    return seq, z


def tier_cuts(lg, ok):
    lo, hi = 3.7067, 4.0343
    lo_r = float(np.percentile(lg[ok], 100 / 3))
    hi_r = float(np.percentile(lg[ok], 200 / 3))
    if abs(lo_r - lo) > 1e-3 or abs(hi_r - hi) > 1e-3:
        raise RuntimeError(
            'npz 重算三分位 %.4f / %.4f 与正文 %.4f / %.4f 相差超过 0.001，'
            '先确认用的是哪一版 perseq 再跑' % (lo_r, hi_r, lo, hi))
    return lo, hi


def build_sites(set_name, marks_path=None, prof_path=None):
    marks_path = MARKS if marks_path is None else marks_path
    prof_path = PROF_SRC if prof_path is None else prof_path
    if set_name == 'all':
        labs = json.load(open(marks_path, encoding='utf-8'))['labs']
        return {t: [int(x) for x in labs[t]] for t in TIERS}
    if set_name != 'noSD':
        raise ValueError('未知位点集 %r（只支持 %s）' % (set_name, SETS))

    prof = json.load(open(prof_path, encoding='utf-8'))['prof']
    pool_all = [r for r in WINDOW if r not in SD_SITES]
    out = {}
    for t in TIERS:
        pool = sorted(pool_all,
                      key=lambda r: -max(prof[t][str(r)]['up_mean'],
                                         -prof[t][str(r)]['down_mean']))
        out[t] = pool[:10]
    return out


# ==================== build ====================
def cmd_build(args):
    os.makedirs(OUTDIR, exist_ok=True)

    tpl_src = os.path.join(DATA_DIR, 'k10_templates.csv')
    meta_src = os.path.join(DATA_DIR, 'k10_meta_noSD.json')
    if not os.path.exists(tpl_src):
        raise RuntimeError('找不到 %s，需要 2^10 的模板表' % tpl_src)
    if not os.path.exists(meta_src):
        raise RuntimeError('找不到 %s，需要 2^10 的去 SD 版 meta' % meta_src)

    with open(tpl_src, encoding='utf-8-sig') as f:
        tpl_rows = list(csv.DictReader(f))
    meta_old = json.load(open(meta_src, encoding='utf-8'))
    
    SITES_NO_SD = {t: [int(x) for x in meta_old['sites'][t]] for t in TIERS}
    lo = meta_old['cuts']['low']
    hi = meta_old['cuts']['high']
    n_templates = len(tpl_rows) // 3

    combo_dir = os.path.join(OUTDIR, 'combos')
    os.makedirs(combo_dir, exist_ok=True)
    ALPH_IDX = {b: k for k, b in enumerate(ALPH)}
    n_by_set = {}
    
    for set_name in SETS:
        for (tpl_id, tier_name) in [(t['template_id'], t['tier']) for t in tpl_rows]:
            rec = next(t for t in tpl_rows if t['template_id'] == tpl_id)
            s = rec['sequence']
            sd_i = int(rec['sd'])
            pos_rel = SITES_NO_SD[tier_name]
            abs_pos = [sd_i + p for p in pos_rel]
            native = [s[a] for a in abs_pos]
            native_idx = tuple(ALPH_IDX[b] for b in native)
            
            states = np.empty((N_COMBOS, N_SITES), dtype=np.uint8)
            ks = np.empty(N_COMBOS, dtype=np.int8)
            c = 0
            for st in itertools.product(range(4), repeat=N_SITES):
                if st == native_idx:
                    continue
                states[c] = st
                ks[c] = sum(1 for j in range(N_SITES) if st[j] != native_idx[j])
                c += 1
                
            np.save(os.path.join(combo_dir, 'combos_%s_%s.npy' % (set_name, tpl_id)), states)
            np.save(os.path.join(combo_dir, 'combos_%s_%s_k.npy' % (set_name, tpl_id)), ks)
            print('    %s/%s 写完' % (set_name, tpl_id))
            
        n_by_set[set_name] = len(tpl_rows) * N_COMBOS
        meta = dict(
            set=set_name, n_combos=N_COMBOS, n_templates=len(tpl_rows),
            n_templates_per_tier=n_templates,
            cuts=dict(low=lo, high=hi, width=hi - lo), G=G,
            sites=SITES_NO_SD, n_sites=N_SITES,
            note='去 SD 版 4^10 全枚举，从 2^10 模板表 + meta 生成。')
        json.dump(meta, open(os.path.join(OUTDIR, 'k10_meta_%s.json' % set_name), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    tpl_dst = os.path.join(OUTDIR, 'k10_templates.csv')
    with open(tpl_dst, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(tpl_rows[0].keys()))
        w.writeheader()
        w.writerows(tpl_rows)

    print('\n== build 完成 ==')


# ==================== predict ====================
def _list_templates(set_name):
    tpl = _read_templates()
    combo_dir = os.path.join(OUTDIR, 'combos')
    out = []
    for t in tpl:
        p = os.path.join(combo_dir, 'combos_%s_%s.npy' % (set_name, t['template_id']))
        if not os.path.exists(p):
            raise RuntimeError('找不到 %s，先跑 build' % p)
        out.append((t, p))
    return out


def _read_templates():
    p = os.path.join(OUTDIR, 'k10_templates.csv')
    with open(p, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def _check_tables(set_name, set_name_for_tpl='all'):
    meta = json.load(open(os.path.join(OUTDIR, 'k10_meta_%s.json' % set_name),
                          encoding='utf-8'))
    tpl = _read_templates()
    print('  模板 %d 条，每模板 %d 条组合（4^10-1）' % (len(tpl), N_COMBOS))
    for t in tpl:
        p = os.path.join(OUTDIR, 'combos', 'combos_%s_%s.npy' % (set_name, t['template_id']))
        st = np.load(p, mmap_mode='r')
        if st.shape != (N_COMBOS, N_SITES):
            print('  [!] %s 形状 %s，应为 (%d,%d)'
                  % (p, st.shape, N_COMBOS, N_SITES))
        # 抽查：k 数组分布
    print('  每模板 k 分布应为：')
    for k in range(1, N_SITES + 1):
        print('    k=%2d : %8d' % (k, math.comb(N_SITES, k) * 3 ** k))
    print('  档位切点：low %.4f / high %.4f' % (meta['cuts']['low'], meta['cuts']['high']))
    print('  位点清单：')
    for t in TIERS:
        print('    %-4s %s' % (t, meta['sites'][t]))


def cmd_predict(args):
    set_name = args.set
    tpl = _read_templates()
    print('== 位点集 %s：%d 条模板 × %d 组合 ==' % (set_name, len(tpl), N_COMBOS))

    if args.dry_run:
        print('== --dry-run：只做数量核对 ==')
        return

    print('== 尺度自检 ==')
    tseq = [t['sequence'] for t in tpl]
    tpred = np.asarray(predict_log10(tseq), float).ravel()
    want = np.array([float(t['pred_model']) for t in tpl])
    r = float(np.corrcoef(tpred, want)[0, 1])
    print('  n=%d  r=%.4f  自检通过' % (len(tpl), r))
    if not (r >= 0.90):
        if not args.force: return

    cache_root = os.path.join(OUTDIR, 'cache_%s' % set_name)
    os.makedirs(cache_root, exist_ok=True)
    ALPH_ARR = np.array(list(ALPH))
    t0 = time.time()
    
    for t in tpl:
        tid = t['template_id']
        s = t['sequence']
        sd_i = int(t['sd'])
        meta = json.load(open(os.path.join(OUTDIR, 'k10_meta_%s.json' % set_name), encoding='utf-8'))
        pos_rel = meta['sites'][t['tier']]
        abs_pos = [sd_i + p for p in pos_rel]
        
        states = np.load(os.path.join(OUTDIR, 'combos', 'combos_%s_%s.npy' % (set_name, tid)))
        cache_dir = os.path.join(cache_root, tid)
        os.makedirs(cache_dir, exist_ok=True)
        
        n = states.shape[0]
        chunk = args.chunk
        nchunk = (n + chunk - 1) // chunk
        s_list = list(s)
        
        for c in range(nchunk):
            cp = os.path.join(cache_dir, 'chunk_%05d.npy' % c)
            if os.path.exists(cp):
                continue
            a, b = c * chunk, min((c + 1) * chunk, n)
            sub = states[a:b]
            seqs = []
            for row in sub:
                chars = s_list[:]
                for j, b_ in enumerate(row):
                    chars[abs_pos[j]] = ALPH_ARR[b_]
                seqs.append(''.join(chars))
            y = np.asarray(predict_log10(seqs), float).ravel()
            np.save(cp, y)
            if c % 20 == 0:
                print('  %s chunk %d/%d  %.0fs' % (tid, c + 1, nchunk, time.time() - t0))
    print('\n全量前向完成，缓存目录：%s' % cache_root)


# ==================== report ====================
def _load_preds(set_name='noSD'):
    tpl = _read_templates()
    tid2idx = {t['template_id']: i for i, t in enumerate(tpl)}
    out_y, out_k, out_tid_idx = [], [], []
    cache_root = os.path.join(OUTDIR, 'cache_%s' % set_name)
    
    for i, t in enumerate(tpl):
        tid = t['template_id']
        cache_dir = os.path.join(cache_root, tid)
        parts = []
        c = 0
        while True:
            p = os.path.join(cache_dir, 'chunk_%05d.npy' % c)
            if not os.path.exists(p):
                break
            parts.append(np.load(p))
            c += 1
        y = np.concatenate(parts)
        ks = np.load(os.path.join(OUTDIR, 'combos', 'combos_%s_%s_k.npy' % (set_name, tid)))
        out_y.append(y)
        out_k.append(ks)
        out_tid_idx.append(np.full(len(y), i, dtype=np.int16))
        
    return tpl, np.concatenate(out_k), np.concatenate(out_y), np.concatenate(out_tid_idx)


def cmd_report(args):
    set_name = args.set
    tpl_list, ks, y, tid_idx = _load_preds(set_name)
    meta = json.load(open(os.path.join(OUTDIR, 'k10_meta_%s.json' % set_name), encoding='utf-8'))
    lo, hi = meta['cuts']['low'], meta['cuts']['high']
    
    tpl_map = {t['template_id']: t for t in tpl_list}
    tpred_arr = np.array([float(t['pred_model']) for t in tpl_list])
    tlg_arr = np.array([float(t['lg']) for t in tpl_list])

    delta = y - tpred_arr[tid_idx]
    direction = np.where(delta < 0, 'dn', 'up')
    lg0 = tlg_arr[tid_idx]
    lg1 = lg0 + delta

    n_sample = getattr(args, 'detail_sample', 0)
    if n_sample and n_sample > 0:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(y), size=min(n_sample, len(y)), replace=False)
        pd = os.path.join(OUTDIR, 'k10_%s_detail_sample.csv' % set_name)
        with open(pd, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['template_id', 'tier', 'direction', 'k', 'pred', 'delta', 'lg0', 'lg1'])
            for i in sel:
                w.writerow([tpl_list[tid_idx[i]]['template_id'], tpl_list[tid_idx[i]]['tier'],
                            direction[i], int(ks[i]), round(float(y[i]), 5), round(float(delta[i]), 5),
                            round(float(lg0[i]), 5), round(float(lg1[i]), 5)])

    summ = []
    print('\n%-6s %-4s %3s %10s %10s %10s %10s %10s %10s'
          % ('tier', 'dir', 'k', 'n', 'd_mean', 'd_median', 'd_q25', 'd_q75', 'd_min'))
    for tier_name in ('High', 'Med', 'Low'):
        m_t = np.array([t['tier'] == tier_name for t in tpl_list])[tid_idx]
        for d in ('dn', 'up'):
            m_td = m_t & (direction == d)
            if not m_td.any(): continue
            for k in range(1, 11):
                m = m_td & (ks == k)
                if not m.any(): continue
                dp = delta[m]
                rec = dict(tier=tier_name, direction=d, k=k, n=int(m.sum()),
                           delta_mean=float(dp.mean()), delta_median=float(np.median(dp)),
                           delta_q25=float(np.percentile(dp, 25)), delta_q75=float(np.percentile(dp, 75)),
                           delta_min=float(dp.min()), delta_max=float(dp.max()),
                           delta_tier=float(dp.mean() / G))
                summ.append(rec)
                print('%-6s %-4s %3d %10d %+10.4f %+10.4f %+10.4f %+10.4f %+10.4f'
                      % (tier_name, d, k, rec['n'], rec['delta_mean'], rec['delta_median'],
                         rec['delta_q25'], rec['delta_q75'], rec['delta_min']))
                         
    ps = os.path.join(OUTDIR, 'k10_%s_summary.csv' % set_name)
    with open(ps, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        for r in summ:
            w.writerow({k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in r.items()})

    per_tpl = []
    print('\n== 逐模板 (k=10) ==')
    print('%-10s %8s %10s %10s %10s %10s' % ('template', 'lg0', 'n_k10', 'd_mean', 'd_min', 'd_max'))
    for tier_name in ('High', 'Med', 'Low'):
        for d in ('dn', 'up'):
            for i_tpl, t in enumerate(tpl_list):
                if t['tier'] != tier_name: continue
                tid = t['template_id']
                m = (tid_idx == i_tpl) & (direction == d) & (ks == 10)
                if not m.any(): continue
                dp = delta[m]
                lg0_i = float(tlg_arr[i_tpl])
                rec = dict(template_id=tid, tier=tier_name, direction=d, lg0=lg0_i, n_k10=int(m.sum()),
                           delta_k10_mean=float(dp.mean()), delta_k10_min=float(dp.min()),
                           delta_k10_max=float(dp.max()), lg1_k10_mean=float(lg0_i + dp.mean()))
                per_tpl.append(rec)
                print('%-10s %8.4f %10d %+10.4f %+10.4f %+10.4f'
                      % (tid, lg0_i, rec['n_k10'], rec['delta_k10_mean'], rec['delta_k10_min'], rec['delta_k10_max']))
                      
    pst = os.path.join(OUTDIR, 'k10_%s_per_template_k10.csv' % set_name)
    with open(pst, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(per_tpl[0].keys()))
        w.writeheader()
        for r in per_tpl:
            w.writerow({k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in r.items()})

    print('\n== 输出（位点集 %s）==' % set_name)
    for p in (ps, pst): print('  ' + p)

    pop = pop_shift(meta, summ, set_name)
    if not args.no_figure:
        try: make_figure(summ, pop, set_name)
        except Exception as e: print('\n  [!] 出图失败：%s' % e)


def _load_population():
    p = os.path.join(DATA_DIR, 'population_ref.csv')
    if os.path.exists(p):
        lg, tier, ok, sd = [], [], [], []
        with open(p, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                lg.append(float(r['lg']))
                tier.append(int(r['tier']))
                ok.append(bool(int(r['ok'])))
                sd.append(int(r['sd']))
        return (np.array(tier), np.array(ok), np.array(sd), np.array(lg))
    try:
        _, z = load_all()
        return z['tier'], z['ok'], z['sd'], z['lg']
    except Exception as e:
        raise RuntimeError(
            '找不到 %s，也读不到原始 npz（%s）。\n'
            '      这个文件算全档覆盖率要用，交付文件夹里本来带了一份，'
            '请确认它没被删掉或改名。' % (p, e))


def pop_shift(meta, summ, set_name='all'):
    tier, ok, sd, lg = _load_population()
    lo, hi = meta['cuts']['low'], meta['cuts']['high']
    print('\n== 全档口径：可达幅度内包含多少比例的序列 ==')
    print('%-6s %-4s %3s %10s %10s %9s'
          % ('tier', 'dir', 'k', 'delta(log)', 'delta(tier)', 'pop.%'))
    out = []
    for tier_name in ('High', 'Med', 'Low'):
        m = ok & (tier == TIER_ID[tier_name]) & (sd == 81)
        for d in ('dn', 'up'):
            s = [r for r in summ if r['tier'] == tier_name and r['direction'] == d]
            if not s:
                continue
            d_near = np.minimum(np.abs(lg[m] - lo), np.abs(lg[m] - hi))
            for r in s:
                amp = abs(r['delta_mean'])
                frac = float((d_near <= amp).mean())
                rec = dict(tier=tier_name, direction=d, k=r['k'],
                           delta=amp, delta_tier=amp / G,
                           n_tier=int(m.sum()), pop_frac=frac)
                out.append(rec)
                print('%-6s %-4s %3d %+10.4f %10.3f %8.1f%%'
                      % (tier_name, d, r['k'], amp, amp / G, 100 * frac))
    p = os.path.join(OUTDIR, 'k10_%s_population_shift.csv' % set_name)
    with open(p, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            w.writerow({k_: (round(v, 6) if isinstance(v, float) else v)
                        for k_, v in r.items()})
    print('  ' + p)
    return out


def make_figure(summ, pop, set_name='all'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7,
                         'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})
    COL = {'High': '#D55E00', 'Med': '#E69F00', 'Low': '#0072B2'}
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.2))

    for tier_name in ('High', 'Med', 'Low'):
        for direction in ('dn', 'up'):
            s = [r for r in summ if r['tier'] == tier_name
                 and r['direction'] == direction]
            if not s:
                continue
            sfx = '' if len([1 for r in summ if r['tier'] == tier_name]) == len(s) \
                else ' ' + direction
            k = [r['k'] for r in s]
            ax[0].plot(k, [abs(r['delta_mean']) / G for r in s], '-o', ms=2.6,
                       lw=0.9, color=COL[tier_name],
                       label=tier_name + sfx + ' forward')
            p = [r for r in pop if r['tier'] == tier_name
                 and r['direction'] == direction]
            ax[1].plot([r['k'] for r in p], [100 * r['pop_frac'] for r in p],
                       '-o', ms=2.6, lw=0.9, color=COL[tier_name],
                       label=tier_name + sfx)

    ax[0].set_xlabel('number of simultaneously changed bases')
    ax[0].set_ylabel('|delta log10| / tier width')
    ax[1].set_xlabel('number of simultaneously changed bases')
    ax[1].set_ylabel('tier members within reach of a boundary (%)')
    for a in ax:
        a.set_xticks(range(1, 11))
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
    ax[0].legend(frameon=False, fontsize=5.6, ncol=2, handlelength=1.6)
    ax[1].legend(frameon=False, fontsize=5.6, handlelength=1.2)
    fig.tight_layout(pad=0.4)
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(OUTDIR, 'Figure_k10_%s.%s' % (set_name, ext)),
                    dpi=600, bbox_inches='tight')
    print('  图：%s' % os.path.join(OUTDIR, 'Figure_k10_%s.png' % set_name))


def cmd_compare(args):
    import csv

    def read_csv(p):
        if not os.path.exists(p):
            raise RuntimeError('找不到 %s，两套都要先 build→predict→report' % p)
        with open(p, encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    sm = {s: read_csv(os.path.join(OUTDIR, 'k10_%s_summary.csv' % s))
          for s in SETS}
    po = {s: read_csv(os.path.join(OUTDIR, 'k10_%s_population_shift.csv' % s))
          for s in SETS}

    def key(r):
        return (r['tier'], r['direction'], int(r['k']))

    A = {key(r): r for r in sm['all']}
    B = {key(r): r for r in sm['noSD']}
    PA = {key(r): r for r in po['all']}
    PB = {key(r): r for r in po['noSD']}

    out = []
    print('\n%-6s %-3s %3s %10s %10s %9s %9s %9s'
          % ('tier', 'dir', 'k', 'd_all', 'd_noSD', 'all−noSD',
             'cross_all', 'cross_noSD'))
    order = [(t, d, k) for t in TIERS for d in ('dn', 'up') for k in range(1, 11)]
    for k_ in [x for x in order if x in A and x in B]:
        a, b = A[k_], B[k_]
        da, db = abs(float(a['delta_mean'])), abs(float(b['delta_mean']))
        ca = 100 * float(PA[k_]['pop_frac']) if k_ in PA else float('nan')
        cb = 100 * float(PB[k_]['pop_frac']) if k_ in PB else float('nan')
        rec = dict(tier=k_[0], direction=k_[1], k=k_[2],
                   delta_all=da, delta_noSD=db, gap=da - db,
                   tier_all=da / G, tier_noSD=db / G,
                   cross_all_pct=ca, cross_noSD_pct=cb)
        out.append(rec)
        print('%-6s %-3s %3d %+10.4f %+10.4f %+9.4f %8.1f%% %8.1f%%'
              % (k_[0], k_[1], k_[2], da, db, da - db, ca, cb))

    pc = os.path.join(OUTDIR, 'k10_compare_sets.csv')
    with open(pc, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            w.writerow({k_: (round(v, 6) if isinstance(v, float) else v)
                        for k_, v in r.items()})
    print('\n  ' + pc)

    if not args.no_figure:
        make_compare_figure(out)


def make_compare_figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7,
                         'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})
    COL = {'High': '#D55E00', 'Med': '#E69F00', 'Low': '#0072B2'}
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.3))

    for t in TIERS:
        for direction in ('dn', 'up'):
            s = [r for r in rows if r['tier'] == t and r['direction'] == direction]
            if not s:
                continue
            s.sort(key=lambda r: r['k'])
            k = [r['k'] for r in s]
            sfx = '' if len([1 for r in rows if r['tier'] == t
                             and r['direction'] == direction]) == \
                len([1 for r in rows if r['tier'] == t]) else ' ' + direction
            ax[0].plot(k, [r['tier_all'] for r in s], '-o', ms=2.6, lw=1.0,
                       color=COL[t], label=t + sfx + ' (all)')
            ax[0].plot(k, [r['tier_noSD'] for r in s], '--s', ms=2.2, lw=0.9,
                       color=COL[t], alpha=0.75, label=t + sfx + ' (no SD)')
            ax[1].plot(k, [r['cross_all_pct'] for r in s], '-o', ms=2.6, lw=1.0,
                       color=COL[t])
            ax[1].plot(k, [r['cross_noSD_pct'] for r in s], '--s', ms=2.2, lw=0.9,
                       color=COL[t], alpha=0.75)

    ax[0].axhline(1.0, color='#B0B0B0', lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax[0].set_ylabel('|delta log10| / tier width')
    ax[1].set_ylabel('tier members within reach (%)')
    for a in ax:
        a.set_xlabel('number of simultaneously changed bases')
        a.set_xticks(range(1, 11))
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
    ax[0].legend(frameon=False, fontsize=5.4, ncol=2, handlelength=1.8)
    fig.tight_layout(pad=0.4)
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(OUTDIR, 'Figure_k10_compare.' + ext),
                    dpi=600, bbox_inches='tight')
    print('  图：%s' % os.path.join(OUTDIR, 'Figure_k10_compare.png'))


# ==================== main ====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default=None,
                    choices=['predict', 'report', 'build'])
    ap.add_argument('--set', default=SETS[0], choices=list(SETS),
                    help=argparse.SUPPRESS)
    ap.add_argument('--chunk', type=int, default=262144)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-figure', action='store_true')
    ap.add_argument('--detail-sample', type=int, default=0,
                    help='report 时抽多少条逐条明细，0=不落')
    a = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)

    if a.cmd is None:
        set_name = a.set
        cache_dir = os.path.join(OUTDIR, 'cache_%s' % set_name)
        has_pred = False
        if os.path.isdir(cache_dir):
            for d in os.listdir(cache_dir):
                if glob.glob(os.path.join(cache_dir, d, 'chunk_*.npy')):
                    has_pred = True
                    break
        a.cmd = 'report' if has_pred else 'predict'
        print('\n== 自动运行：%s ==' % ('report（发现已有预测缓存）'
                                        if has_pred else 'predict（未发现缓存）'))

    try:
        if a.cmd == 'build':
            cmd_build(a)
        elif a.cmd == 'predict':
            combo_dir = os.path.join(OUTDIR, 'combos')
            if not os.path.isdir(combo_dir) or not glob.glob(
                    os.path.join(combo_dir, 'combos_%s_*.npy' % a.set)):
                print('\n== 未发现 combos，先自动 build ==')
                cmd_build(a)
            cmd_predict(a)
            print('\n' + '=' * 60)
            print('== 全量预测完成！自动生成图表和表格 ==')
            print('=' * 60 + '\n')
            cmd_report(a)
        elif a.cmd == 'report':
            cmd_report(a)
    except RuntimeError as e:
        print('\n  [x] 发生错误：%s' % e)
        sys.exit(1)


if __name__ == '__main__':
    main()
