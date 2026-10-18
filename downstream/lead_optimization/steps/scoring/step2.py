#!/usr/bin/env python3
# -*- coding: gbk -*-

import os
import sys
import argparse
import time
import numpy as np
import pandas as pd
from scipy.stats import zscore
from multiprocessing import Pool

np.random.seed(1)


# ============================================================
# 1. RGES 核心函数：保持原逻辑
# ============================================================
def score_rges_up(gene_up, dz_de):
    thrs = (2, 2)
    gene_up = set.intersection(gene_up, set(dz_de.index))
    up_tags_position = dz_de.loc[list(gene_up)].sort_values(by='RANK').RANK

    if len(gene_up) >= thrs[0]:
        a_up = max(map(
            lambda x: float(x) / len(gene_up) - up_tags_position.iloc[x - 1] / float(dz_de.shape[0]),
            range(1, len(gene_up) + 1)
        ))
        b_up = max(map(
            lambda x: up_tags_position.iloc[x - 1] / float(dz_de.shape[0]) - float(x - 1) / len(gene_up),
            range(1, len(gene_up) + 1)
        ))
        ks_up = a_up if a_up > b_up else -b_up
    else:
        ks_up = 0

    return ks_up


def score_rges_down(gene_down, dz_de):
    thrs = (2, 2)
    gene_down = set.intersection(gene_down, set(dz_de.index))
    down_tags_position = dz_de.loc[list(gene_down)].sort_values(by='RANK').RANK

    if len(gene_down) >= thrs[1]:
        a_down = max(map(
            lambda x: float(x) / len(gene_down) - down_tags_position.iloc[x - 1] / float(dz_de.shape[0]),
            range(1, len(gene_down) + 1)
        ))
        b_down = max(map(
            lambda x: down_tags_position.iloc[x - 1] / float(dz_de.shape[0]) - float(x - 1) / len(gene_down),
            range(1, len(gene_down) + 1)
        ))
        ks_down = a_down if a_down > b_down else -b_down
    else:
        ks_down = 0

    return ks_down


def single_run(params):
    num_genes, dzde, NP, rdc_transcrptm = params

    tmp_up, tmp_down = [], []

    for _ in range(NP):
        gene_sele = set(np.random.choice(rdc_transcrptm, num_genes, replace=False))

        score_up = score_rges_up(gene_sele, dzde)
        score_down = score_rges_down(gene_sele, dzde)

        tmp_up.append(score_up)
        tmp_down.append(score_down)

    return tmp_up, tmp_down, num_genes


def calculate_gene_contributions(gene_up, gene_down, dz_de):
    """
    对单个 Signature_ID 计算 gene contribution。

    注意：
    这个函数不做 compound-level 聚合。
    它只负责当前 signature 的 contribution。
    后面再根据 signature_map 聚合回 compound-level。
    """
    N = float(dz_de.shape[0])
    contributions = {}

    # drug-down genes 如果落在疾病高rank端，说明逆转疾病上调基因
    down_intersect = set.intersection(set(gene_down), set(dz_de.index))

    if down_intersect:
        ranks_down = dz_de.loc[list(down_intersect), 'RANK']

        if isinstance(ranks_down, pd.DataFrame):
            ranks_down = ranks_down.groupby(ranks_down.index).first()['RANK']

        for g, r_g in ranks_down.items():
            contributions[g] = (N - r_g + 1.0) / N

    # drug-up genes 如果落在疾病低rank端，说明逆转疾病下调基因
    up_intersect = set.intersection(set(gene_up), set(dz_de.index))

    if up_intersect:
        ranks_up = dz_de.loc[list(up_intersect), 'RANK']

        if isinstance(ranks_up, pd.DataFrame):
            ranks_up = ranks_up.groupby(ranks_up.index).first()['RANK']

        for g, r_g in ranks_up.items():
            contributions[g] = r_g / N

    return contributions


def score_norm_rges(gene_up, gene_down, dz_de, bgrd):
    """
    对单个 Signature_ID 计算 Z-RGES。
    """
    up_tags_position = dz_de.loc[list(gene_up)].sort_values(by='RANK').RANK
    down_tags_position = dz_de.loc[list(gene_down)].sort_values(by='RANK').RANK

    if len(gene_up) >= 2:
        a_up = max(map(
            lambda x: float(x) / len(gene_up) - up_tags_position.iloc[x - 1] / float(dz_de.shape[0]),
            range(1, len(gene_up) + 1)
        ))
        b_up = max(map(
            lambda x: up_tags_position.iloc[x - 1] / float(dz_de.shape[0]) - float(x - 1) / len(gene_up),
            range(1, len(gene_up) + 1)
        ))
        ks_up = a_up if a_up > b_up else -b_up
    else:
        ks_up = 0

    if len(gene_down) >= 2:
        a_down = max(map(
            lambda x: float(x) / len(gene_down) - down_tags_position.iloc[x - 1] / float(dz_de.shape[0]),
            range(1, len(gene_down) + 1)
        ))
        b_down = max(map(
            lambda x: down_tags_position.iloc[x - 1] / float(dz_de.shape[0]) - float(x - 1) / len(gene_down),
            range(1, len(gene_down) + 1)
        ))
        ks_down = a_down if a_down > b_down else -b_down
    else:
        ks_down = 0

    bgrd_up, bgrd_down = bgrd

    z_up = zscore(np.array([ks_up] + bgrd_up))[0]
    z_down = zscore(np.array([ks_down] + bgrd_down))[0]

    score = z_up - z_down

    return score


def profile_score(params):
    """
    对一个 Signature_ID 计算：
    1. Z-RGES
    2. signature-level gene contribution
    """
    signature_id, profile, dzde, permt_bgrd, score_fun = params

    up_genes = set(profile.loc[profile == 1].index)
    down_genes = set(profile.loc[profile == -1].index)

    bins_up = [int(b.split('_')[1]) for b in permt_bgrd.index if b.startswith('Up')]
    bins_down = [int(b.split('_')[1]) for b in permt_bgrd.index if b.startswith('Down')]

    mark_up = min(bins_up, key=lambda x: abs(x - len(up_genes))) if len(up_genes) > 0 else min(bins_up)
    mark_down = min(bins_down, key=lambda x: abs(x - len(down_genes))) if len(down_genes) > 0 else min(bins_down)

    bgrd_up = permt_bgrd.loc[f'Up_{mark_up}'].to_list()
    bgrd_down = permt_bgrd.loc[f'Down_{mark_down}'].to_list()

    rges_bgrd = (bgrd_up, bgrd_down)

    rev_score = score_fun(up_genes, down_genes, dzde, rges_bgrd)

    gene_contribs = calculate_gene_contributions(up_genes, down_genes, dzde)

    return signature_id, rev_score, gene_contribs


# ============================================================
# 2. 主程序
# ============================================================
if __name__ == '__main__':

    pathname = os.path.dirname(sys.argv[0])
    path = os.path.abspath(pathname)
    GATE = path.split('code')[0]

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dzSigFile',
        type=str,
        required=True,
        help='Disease signature file. Must contain GeneSymbol and Value columns.'
    )

    parser.add_argument(
        '--cmpdLibID',
        type=str,
        required=True,
        help='STEP1 output: GeneSymbol x Signature_ID discrete matrix.'
    )

    parser.add_argument(
        '--signatureMap',
        type=str,
        required=True,
        help='STEP1 output: Signature_ID to Compound_ID mapping CSV.'
    )

    parser.add_argument(
        '--cpu_num',
        type=int,
        default=10,
        help='Number of CPU cores.'
    )

    parser.add_argument(
        '--RGES_bgrd_ID',
        type=str,
        default='NONE',
        help='Use NONE to generate new background. Otherwise provide existing background ID.'
    )

    parser.add_argument(
        '--jobSuffix',
        type=str,
        default='Selected2198_Top225_Unaggregated',
        help='Suffix added to output prefix to avoid mixing with old 978 background.'
    )

    parser.add_argument(
        '--NP',
        type=int,
        default=1500,
        help='Number of permutations per gene-set size.'
    )

    args = parser.parse_args()

    VERYBGN = time.time()

    base_prefix = os.path.basename(args.dzSigFile).replace('DZSIG__', '').replace('.csv', '')
    job_prefix = f"{base_prefix}_{args.jobSuffix}"

    os.makedirs(GATE + 'logs/', exist_ok=True)
    os.makedirs(GATE + 'data/dzsig/', exist_ok=True)
    os.makedirs(GATE + 'data/reversal_score/', exist_ok=True)

    logfilename = GATE + f'logs/logfile_drugScreen_{job_prefix}.txt'
    flog = open(logfilename, 'w')

    print(f"Created log file: {logfilename}")
    flog.write(f"Created log file: {logfilename}\n")

    print(f">>> job_prefix: {job_prefix}")
    flog.write(f"job_prefix: {job_prefix}\n")

    # ========================================================
    # 3. 生成或读取 permutation background
    # ========================================================
    if args.RGES_bgrd_ID == 'NONE':
        bgrd_file = GATE + f'data/dzsig/BGRD__{job_prefix}.pkl'

        print(">>> Start RGES permutation background generation...")
        flog.write("Start RGES permutation background generation...\n")

        # 读取 STEP1 输出的 GeneSymbol x Signature_ID 矩阵
        tmp_df = pd.read_csv(args.cmpdLibID, index_col=0)
        tmp_df.index = tmp_df.index.astype(str)

        gene_sele = tmp_df.index.astype(str).tolist()

        # 读取疾病文件，不修改原始 dzSigFile
        dzde_perm = pd.read_csv(args.dzSigFile, index_col='GeneSymbol')
        dzde_perm.index = dzde_perm.index.astype(str)
        dzde_perm = dzde_perm[~dzde_perm.index.duplicated(keep='first')]

        # 保持原始逻辑：在完整疾病文件上 rank
        dzde_perm['RANK'] = dzde_perm['Value'].rank(ascending=False)

        # 自动取 compound genes 和 disease genes 交集
        rdc_transcrptm_perm = [g for g in gene_sele if g in dzde_perm.index]

        print(">>> [Permutation universe check]")
        print(f"  compound/signature genes: {len(gene_sele)}")
        print(f"  disease genes: {dzde_perm.shape[0]}")
        print(f"  intersection genes: {len(rdc_transcrptm_perm)}")

        flog.write("[Permutation universe check]\n")
        flog.write(f"compound/signature genes: {len(gene_sele)}\n")
        flog.write(f"disease genes: {dzde_perm.shape[0]}\n")
        flog.write(f"intersection genes: {len(rdc_transcrptm_perm)}\n")

        if len(rdc_transcrptm_perm) < 100:
            flog.close()
            raise ValueError("compound genes 和 disease genes 交集太少，请检查 GeneSymbol 是否一致。")

        B = 1
        NP = args.NP

        bins = range(2, len(rdc_transcrptm_perm), B)

        def param_gen(bins_):
            for num in bins_:
                yield num, dzde_perm, NP, rdc_transcrptm_perm

        mtx, title = [], []

        with Pool(args.cpu_num) as pl_perm:
            for tmp_up, tmp_down, num in pl_perm.imap(single_run, param_gen(bins)):
                mtx.append(tmp_up)
                mtx.append(tmp_down)

                title += [f'Up_{num}', f'Down_{num}']

                if num % 50 == 0:
                    print(f"  permutation bin finished: {num}")

        mtx = pd.DataFrame(
            data=mtx,
            index=title,
            columns=[f'RGES_Rnd{i}' for i in range(NP)]
        )

        mtx.to_pickle(bgrd_file)

        print(f">>> PERMUTATION DONE. Background saved: {bgrd_file}")
        flog.write(f"PERMUTATION DONE. Background saved: {bgrd_file}\n")

    else:
        bgrd_file = GATE + f'data/dzsig/BGRD__{args.RGES_bgrd_ID}.pkl'

        if not os.path.exists(bgrd_file):
            flog.close()
            raise FileNotFoundError(f"指定的 background 文件不存在: {bgrd_file}")

        print(f">>> Using existing background: {bgrd_file}")
        flog.write(f"Using existing background: {bgrd_file}\n")

    # ========================================================
    # 4. 读取 library 和 disease，计算 signature-level Z-RGES
    # ========================================================
    print(">>> Start signature-level screening...")
    flog.write("Start signature-level screening...\n")

    # 输入是 GeneSymbol x Signature_ID
    lib_raw = pd.read_csv(args.cmpdLibID, index_col=0)
    lib_raw.index = lib_raw.index.astype(str)
    lib_raw = lib_raw[~lib_raw.index.duplicated(keep='first')]

    # 转置为 Signature_ID x GeneSymbol
    library = lib_raw.T
    library.index = library.index.astype(str)
    library.columns = library.columns.astype(str)

    dzde_rev = pd.read_csv(args.dzSigFile, index_col='GeneSymbol')
    dzde_rev.index = dzde_rev.index.astype(str)
    dzde_rev = dzde_rev[~dzde_rev.index.duplicated(keep='first')]

    # 不改原始疾病文件，保持原始逻辑：在完整疾病文件上 rank
    dzde_rev['RANK'] = dzde_rev['Value'].rank(ascending=False)

    permt_bgrd = pd.read_pickle(bgrd_file)

    # 自动取交集
    rdc_transcrptm_rev = set.intersection(set(library.columns), set(dzde_rev.index))
    library = library.loc[:, library.columns.isin(rdc_transcrptm_rev)]

    print(">>> [Screening universe check]")
    print(f"  library genes: {len(set(library.columns))}")
    print(f"  disease genes: {dzde_rev.shape[0]}")
    print(f"  intersection genes: {len(rdc_transcrptm_rev)}")
    print(f"  signatures: {library.shape[0]}")

    flog.write("[Screening universe check]\n")
    flog.write(f"library genes: {len(set(library.columns))}\n")
    flog.write(f"disease genes: {dzde_rev.shape[0]}\n")
    flog.write(f"intersection genes: {len(rdc_transcrptm_rev)}\n")
    flog.write(f"signatures: {library.shape[0]}\n")

    if len(rdc_transcrptm_rev) < 100:
        flog.close()
        raise ValueError("library 和 disease 交集太少，请检查化合物矩阵行名是否为 GeneSymbol。")

    def param_iter_rev():
        for signature_id, profile in library.iterrows():
            yield signature_id, profile, dzde_rev, permt_bgrd, score_norm_rges

    result = []
    contributions_list = []

    with Pool(args.cpu_num) as pl_rev:
        for signature_id, rev_score, gene_contribs in pl_rev.imap(profile_score, param_iter_rev()):
            result.append([signature_id, rev_score])

            for g, s_g in gene_contribs.items():
                contributions_list.append([signature_id, g, s_g])

            if len(result) % 500 == 0:
                print(f"  {len(result)} / {library.shape[0]} signatures finished")

    # ========================================================
    # 5. 保存 signature-level 结果
    # ========================================================
    result = pd.DataFrame(data=result, columns=['Signature_ID', 'Z_RGES'])
    result = result.sort_values(by='Z_RGES')

    sig_result_file = GATE + f'data/reversal_score/{job_prefix}_RGES_norm_signature_level.csv'
    result.to_csv(sig_result_file, index=False)

    contrib_df = pd.DataFrame(
        data=contributions_list,
        columns=['Signature_ID', 'GeneSymbol', 'Contribution_sg']
    )

    contrib_df = contrib_df.sort_values(
        by=['Signature_ID', 'Contribution_sg'],
        ascending=[True, False]
    )

    sig_contrib_file = GATE + f'data/reversal_score/{job_prefix}_Gene_Contributions_sg_signature_level.csv'
    contrib_df.to_csv(sig_contrib_file, index=False)

    print(f">>> signature-level Z-RGES saved: {sig_result_file}")
    print(f">>> signature-level gene contributions saved: {sig_contrib_file}")

    flog.write(f"signature-level Z-RGES saved: {sig_result_file}\n")
    flog.write(f"signature-level gene contributions saved: {sig_contrib_file}\n")

    # ========================================================
    # 6. 根据 signatureMap 聚合到 compound-level
    # ========================================================
    sigmap = pd.read_csv(args.signatureMap)
    sigmap['Signature_ID'] = sigmap['Signature_ID'].astype(str)
    sigmap['Compound_ID'] = sigmap['Compound_ID'].astype(str)

    # ----------------------------
    # 6.1 compound-level Z-RGES
    # ----------------------------
    merged_res = result.merge(sigmap, on='Signature_ID', how='left')

    if merged_res['Compound_ID'].isna().any():
        bad = merged_res.loc[merged_res['Compound_ID'].isna(), 'Signature_ID'].head(10).tolist()
        flog.close()
        raise ValueError(f"有 Signature_ID 没有匹配到 Compound_ID，例如: {bad}")

    compound_res = (
        merged_res
        .groupby('Compound_ID')
        .agg(
            Z_RGES_median=('Z_RGES', 'median'),
            Z_RGES_mean=('Z_RGES', 'mean'),
            Z_RGES_min=('Z_RGES', 'min'),
            Z_RGES_max=('Z_RGES', 'max'),
            n_signatures=('Z_RGES', 'size'),
            negative_fraction=('Z_RGES', lambda x: float((x < 0).mean()))
        )
        .reset_index()
        .sort_values(by='Z_RGES_median')
    )

    compound_result_file = GATE + f'data/reversal_score/{job_prefix}_RGES_norm_compound_level.csv'
    compound_res.to_csv(compound_result_file, index=False)

    print(f">>> compound-level Z-RGES saved: {compound_result_file}")
    flog.write(f"compound-level Z-RGES saved: {compound_result_file}\n")

    # ----------------------------
    # 6.2 compound-level gene contribution
    # ----------------------------
    merged_contrib = contrib_df.merge(sigmap, on='Signature_ID', how='left')

    if merged_contrib['Compound_ID'].isna().any():
        bad = merged_contrib.loc[merged_contrib['Compound_ID'].isna(), 'Signature_ID'].head(10).tolist()
        flog.close()
        raise ValueError(f"有 gene contribution 的 Signature_ID 没有匹配到 Compound_ID，例如: {bad}")

    # 每个 compound 总共有多少个 signature
    n_sig = (
        sigmap
        .groupby('Compound_ID')
        .size()
        .rename('n_signatures_total')
        .reset_index()
    )

    # 只统计该 gene 被选中的 signature
    hit_summary = (
        merged_contrib
        .groupby(['Compound_ID', 'GeneSymbol'])
        .agg(
            Contribution_sg_hit_median=('Contribution_sg', 'median'),
            Contribution_sg_hit_mean=('Contribution_sg', 'mean'),
            Contribution_sg_hit_max=('Contribution_sg', 'max'),
            n_signatures_hit=('Signature_ID', 'nunique')
        )
        .reset_index()
    )

    compound_contrib = hit_summary.merge(n_sig, on='Compound_ID', how='left')

    # 关键：没有命中的 signature，贡献度按 0 处理
    compound_contrib['Contribution_sg_mean0'] = (
        compound_contrib['Contribution_sg_hit_mean'] *
        compound_contrib['n_signatures_hit'] /
        compound_contrib['n_signatures_total']
    )

    compound_contrib['hit_fraction'] = (
        compound_contrib['n_signatures_hit'] /
        compound_contrib['n_signatures_total']
    )

    compound_contrib = compound_contrib.sort_values(
        by=['Compound_ID', 'Contribution_sg_mean0'],
        ascending=[True, False]
    )

    compound_contrib_file = GATE + f'data/reversal_score/{job_prefix}_Gene_Contributions_sg_compound_level.csv'
    compound_contrib.to_csv(compound_contrib_file, index=False)

    print(f">>> compound-level gene contributions saved: {compound_contrib_file}")
    flog.write(f"compound-level gene contributions saved: {compound_contrib_file}\n")

    # ========================================================
    # 7. 结束
    # ========================================================
    total_time = time.time() - VERYBGN

    print("\n?? STEP2 finished.")
    print(f"Total time: {total_time:.2f} seconds")
    print("\nMain output:")
    print(f"  compound-level Z-RGES: {compound_result_file}")
    print(f"  compound-level gene contribution: {compound_contrib_file}")
    print("\nSupplementary output:")
    print(f"  signature-level Z-RGES: {sig_result_file}")
    print(f"  signature-level gene contribution: {sig_contrib_file}")

    flog.write(f"TOTAL TIME: {total_time:.2f} seconds.\n")
    flog.close()