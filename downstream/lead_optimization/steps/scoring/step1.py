# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import argparse

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)
DATA_DISEASE_DIR = os.path.join(PROJECT_ROOT, "data", "disease")
OLS_WEIGHT_FILE_DEFAULT = os.path.join(DATA_DISEASE_DIR, "Broad_OLS_WEIGHTS.csv")
SELECTED_GENE_FILE_DEFAULT = os.path.join(DATA_DISEASE_DIR, "selected_genes.csv")
OUT_DIR_DEFAULT = os.path.join(PROJECT_ROOT, "results", "zscore", "L1000_GPS_Input")

# ============================================================
# 0. 配置区：命令行参数
# ============================================================
parser = argparse.ArgumentParser(
    description="STEP1: OLS inference + selected gene filtering + TopK discretization for Z-RGES."
)

parser.add_argument(
    "--run-id",
    required=True,
    help="本次任务名称，会写入输出文件名，例如 HCC_POSITIVE_VALIDATION 或 HCC_MODEL_PREDICTED"
)

parser.add_argument(
    "--input-files",
    nargs="+",
    required=True,
    help="一个或多个 978 Entrez ΔX CSV 文件。行=Entrez_ID，列=signature"
)

parser.add_argument(
    "--ols-weight-file",
    default=OLS_WEIGHT_FILE_DEFAULT,
    help="Broad OLS 权重矩阵"
)

parser.add_argument(
    "--selected-gene-file",
    default=SELECTED_GENE_FILE_DEFAULT,
    help="selected_genes.csv，一列 GeneSymbol"
)

parser.add_argument(
    "--out-dir",
    default=OUT_DIR_DEFAULT,
    help="STEP1 输出目录"
)

parser.add_argument(
    "--top-k-ratio",
    type=float,
    default=0.10,
    help="Top/Bottom gene比例，默认0.10"
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=1000,
    help="MyGene 查询批次大小"
)

args = parser.parse_args()

DISEASE_NAME = args.run_id
INPUT_978_FILES = args.input_files
OLS_WEIGHT_FILE = args.ols_weight_file
SELECTED_GENE_FILE = args.selected_gene_file
OUT_DIR = args.out_dir
TOP_K_RATIO = args.top_k_ratio
BATCH_SIZE = args.batch_size

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 1. 工具函数
# ============================================================
def read_selected_genes(path):
    """
    selected_genes.csv 已确认是一列 GeneSymbol。
    """
    s = pd.read_csv(path, header=None).iloc[:, 0]
    s = s.dropna().astype(str).str.strip()
    s = s[~s.isin(["", "GeneSymbol", "gene", "symbol", "GENE", "SYMBOL"])]
    return sorted(set(s.tolist()))


def map_entrez_to_symbol(entrez_ids):
    """
    把 OLS 里的 Entrez ID 转成 GeneSymbol。
    """
    entrez_ids = pd.Series(entrez_ids).dropna().astype(str).unique().tolist()
    import mygene

    import mygene

    mg = mygene.MyGeneInfo()

    mapping = {}

    for i in range(0, len(entrez_ids), BATCH_SIZE):
        batch = entrez_ids[i:i + BATCH_SIZE]
        print(f"  MyGene Entrez→Symbol mapping: {i + 1}-{i + len(batch)} / {len(entrez_ids)}")

        q = mg.querymany(
            batch,
            scopes="entrezgene",
            fields="symbol",
            species="human",
            as_dataframe=True,
            verbose=False
        )

        if "symbol" in q.columns:
            tmp = q["symbol"].dropna().to_dict()
            tmp = {str(k): str(v) for k, v in tmp.items()}
            mapping.update(tmp)

    # 你之前手动补过这个
    mapping["79686"] = "SYNE3"

    return mapping


def rescue_selected_symbols_unique(missing_symbols, ols_symbols):
    """
    对 selected_genes.csv 中未直接匹配到 OLS gene universe 的 symbol 做严格 alias rescue。

    只接受：
    selected symbol → MyGene current symbol/alias → 唯一命中 OLS symbols

    不接受 ambiguous rescue。
    """
    missing_symbols = sorted(set([str(x) for x in missing_symbols]))
    ols_symbols = set([str(x) for x in ols_symbols])

    import mygene

    mg = mygene.MyGeneInfo()

    rows = []
    rescue_map = {}

    batch_size = 500

    for i in range(0, len(missing_symbols), batch_size):
        batch = missing_symbols[i:i + batch_size]
        print(f"  MyGene alias rescue query: {i + 1}-{i + len(batch)} / {len(missing_symbols)}")

        q = mg.querymany(
            batch,
            scopes="symbol,alias,retired",
            fields="symbol,alias,entrezgene,name",
            species="human",
            as_dataframe=False,
            verbose=False
        )

        for item in q:
            query = str(item.get("query", ""))
            current_symbol = item.get("symbol", None)
            entrez = item.get("entrezgene", None)
            aliases = item.get("alias", [])

            if aliases is None:
                aliases = []
            if isinstance(aliases, str):
                aliases = [aliases]

            candidates = set()

            if current_symbol is not None:
                candidates.add(str(current_symbol))

            for a in aliases:
                candidates.add(str(a))

            hits_in_ols = sorted(candidates & ols_symbols)

            if len(hits_in_ols) == 1:
                status = "unique_rescue"
                rescued_symbol = hits_in_ols[0]
                rescue_map[query] = rescued_symbol
            elif len(hits_in_ols) > 1:
                status = "ambiguous"
                rescued_symbol = ";".join(hits_in_ols)
            else:
                status = "no_rescue"
                rescued_symbol = ""

            rows.append({
                "Selected_symbol": query,
                "MyGene_current_symbol": current_symbol,
                "Entrez": entrez,
                "All_candidate_symbols": ";".join(sorted(candidates)),
                "Hits_in_OLS_symbols": ";".join(hits_in_ols),
                "n_hits_in_OLS": len(hits_in_ols),
                "Status": status,
                "Rescued_OLS_symbol": rescued_symbol
            })

    rescue_detail = pd.DataFrame(rows)

    return rescue_map, rescue_detail


def infer_11350_from_978_delta(X_978, weight_file):
    """
    X_978: 978 genes × signatures，index = Entrez ID

    OLS 矩阵格式：
      第 1 列 = OFFSET
      中间列 = 978 Entrez ID
      最后一列 = 11350 inferred Entrez ID

    因为输入是 ΔX：
      inferred ΔX = W × ΔX

    所以不加 OFFSET。
    """
    print(">>> 读取 OLS 权重矩阵...")
    W_raw = pd.read_csv(weight_file)
    W_raw.columns = W_raw.columns.astype(str)

    offset_col = W_raw.columns[0]
    inferred_gene_col = W_raw.columns[-1]

    print(f"  OFFSET列: {offset_col}")
    print(f"  inferred gene列: {inferred_gene_col}")

    W_raw[inferred_gene_col] = W_raw[inferred_gene_col].astype(str)
    W_raw = W_raw.set_index(inferred_gene_col)

    Wcoef = W_raw.drop(columns=[offset_col])
    Wcoef.columns = Wcoef.columns.astype(str)
    Wcoef.index = Wcoef.index.astype(str)

    X_978.index = X_978.index.astype(str)

    common_lm = [g for g in Wcoef.columns if g in X_978.index]

    print(f"  输入978矩阵基因数: {X_978.shape[0]}")
    print(f"  OLS权重矩阵landmark列数: {Wcoef.shape[1]}")
    print(f"  交集landmark基因数: {len(common_lm)}")

    if len(common_lm) < 900:
        raise ValueError(
            "978 landmark gene 交集太少。请检查 978 矩阵行名和 OLS 矩阵列名是否都是 Entrez ID。"
        )

    X_use = X_978.loc[common_lm].astype(np.float32)
    W_use = Wcoef[common_lm].astype(np.float32)

    print(">>> 正在推断 11350 inferred genes：inferred ΔX = W × ΔX，不加 OFFSET...")
    Y_inf = W_use.to_numpy(dtype=np.float32) @ X_use.to_numpy(dtype=np.float32)

    Y_inf = pd.DataFrame(
        Y_inf,
        index=W_use.index.astype(str),
        columns=X_use.columns
    )

    # 如果 inferred 里意外包含 measured 978，优先保留 measured
    Y_inf = Y_inf.loc[~Y_inf.index.isin(X_use.index)]

    X_full = pd.concat([X_use, Y_inf], axis=0)
    X_full = X_full[~X_full.index.duplicated(keep="first")]

    print(f"  合并后 Entrez gene 数: {X_full.shape[0]}")

    return X_full


def make_unique_signature_names(columns):
    """
    兼容两种输入：

    1. 普通输入：
       column = Compound_ID
       如果重复，则生成 Compound_ID__sig1, Compound_ID__sig2 ...

    2. 阳性药物验证输入：
       column = Compound_ID@@SIG@@cell_line@@sigN@@match_method
       Signature_ID = 原始 column
       Compound_ID = @@SIG@@ 前面的部分
    """
    signature_ids = []
    compound_ids = []
    counter = {}

    for col in columns:
        col = str(col)

        if "@@SIG@@" in col:
            compound_id = col.split("@@SIG@@", 1)[0]
            signature_id = col
        else:
            compound_id = col
            counter[compound_id] = counter.get(compound_id, 0) + 1
            signature_id = f"{compound_id}__sig{counter[compound_id]}"

        signature_ids.append(signature_id)
        compound_ids.append(compound_id)

    sigmap = pd.DataFrame({
        "Signature_ID": signature_ids,
        "Compound_ID": compound_ids
    })

    return signature_ids, sigmap


def discretize_topk(df, k):
    """
    df: GeneSymbol × Signature_ID，连续 ΔX
    输出：GeneSymbol × Signature_ID，值为 -1/0/1
    """
    out = pd.DataFrame(0, index=df.index, columns=df.columns, dtype=np.int8)

    for col in df.columns:
        s = df[col].dropna()

        if s.shape[0] < 2 * k:
            raise ValueError(f"{col} 可用基因数 {s.shape[0]} 小于 2*k={2*k}")

        top = s.nlargest(k).index
        bottom = s.nsmallest(k).index

        out.loc[top, col] = 1
        out.loc[bottom, col] = -1

    return out


# ============================================================
# 2. 读取并横向拼接两个 978 ΔX 矩阵
# ============================================================
print(f">>> [1/7] 读取 {DISEASE_NAME} 的 978 ΔX 矩阵...")

df_list = []

for f in INPUT_978_FILES:
    if not os.path.exists(f):
        print(f"?? 找不到文件: {f}")
        continue

    df = pd.read_csv(f, index_col=0)
    df.index = df.index.astype(str)
    df = df.apply(pd.to_numeric, errors="coerce")

    print(f"  {os.path.basename(f)}: {df.shape[0]} genes × {df.shape[1]} signatures")
    df_list.append(df)

if len(df_list) == 0:
    raise FileNotFoundError("没有读取到任何 978 ΔX 文件。")

# 这里只拼接，不按药物聚合
combined_978 = pd.concat(df_list, axis=1)

# 行名重复时合并；这是同一 Entrez 基因重复的处理，不是药物聚合
combined_978 = combined_978.groupby(combined_978.index).mean()

print(f"  拼接后: {combined_978.shape[0]} genes × {combined_978.shape[1]} signatures")


# ============================================================
# 3. OLS 推断：978 → 11350，并合并成 12328 左右
# ============================================================
print(">>> [2/7] 用 OLS 权重推断 11350 inferred genes...")
X_full_entrez = infer_11350_from_978_delta(combined_978, OLS_WEIGHT_FILE)


# ============================================================
# 4. Entrez ID → GeneSymbol
# ============================================================
print(">>> [3/7] Entrez ID 转 GeneSymbol...")
entrez2symbol = map_entrez_to_symbol(X_full_entrez.index)

X_full_symbol = X_full_entrez.copy()
X_full_symbol.index = X_full_symbol.index.map(lambda x: entrez2symbol.get(str(x), np.nan))
X_full_symbol = X_full_symbol.dropna()
X_full_symbol.index = X_full_symbol.index.astype(str)

# 重复 GeneSymbol 合并
X_full_symbol = X_full_symbol.groupby(X_full_symbol.index).mean()

ols_symbols = set(X_full_symbol.index.astype(str))

print(f"  转为 Symbol 后 gene 数: {X_full_symbol.shape[0]}")


# ============================================================
# 5. 读取 selected genes，并在 STEP1 内部做严格 unique alias rescue
# ============================================================
print(">>> [4/7] 读取 selected_genes.csv，并做严格 unique alias rescue...")

selected_symbols_raw = read_selected_genes(SELECTED_GENE_FILE)
selected_raw_set = set(selected_symbols_raw)

direct_matched = sorted(selected_raw_set & ols_symbols)
direct_missing = sorted(selected_raw_set - ols_symbols)

print(f"  selected raw genes: {len(selected_raw_set)}")
print(f"  direct matched: {len(direct_matched)}")
print(f"  direct missing: {len(direct_missing)}")

rescue_map, rescue_detail = rescue_selected_symbols_unique(direct_missing, ols_symbols)

n_unique_rescue = len(rescue_map)

selected_symbols_mapped = set([
    rescue_map.get(g, g) for g in selected_symbols_raw
])

common_selected = sorted(ols_symbols & selected_symbols_mapped)

print("\n========== Selected gene mapping summary ==========")
print(f"  direct matched: {len(direct_matched)}")
print(f"  direct missing: {len(direct_missing)}")
print(f"  unique rescue: {n_unique_rescue}")
print(f"  matched after unique rescue: {len(common_selected)}")

if len(common_selected) < 1000:
    raise ValueError("最终 selected ∩ L1000-OLS gene universe 少于 1000，建议检查 selected_genes 或 gene symbol 映射。")

# 仅保留内存中的 mapping/rescue 统计；STEP1 默认只输出 step1_bundle.pkl。
missing_after_mapping = sorted(selected_symbols_mapped - ols_symbols)
print(f"  missing after mapping: {len(missing_after_mapping)}")


# ============================================================
# 6. 根据最终 gene universe 自动设置 TopK，并动态命名输出文件
# ============================================================
print(">>> [5/7] 构建最终 selected gene universe，并自动设置 TopK...")

FINAL_GENE_N = len(common_selected)
TOP_K = int(round(FINAL_GENE_N * TOP_K_RATIO))

if TOP_K < 50:
    raise ValueError(f"TOP_K={TOP_K} 太小，说明最终 gene universe 太少。")

print(f"  Final selected ∩ L1000-OLS genes: {FINAL_GENE_N}")
print(f"  Auto TOP_K = round({FINAL_GENE_N} × {TOP_K_RATIO}) = {TOP_K}")

X_selected = X_full_symbol.loc[common_selected].copy()
X_selected.index.name = "GeneSymbol"

BUNDLE_OUTPUT = f"{OUT_DIR}/L1000_{DISEASE_NAME}_OLS_Selected{FINAL_GENE_N}_step1_bundle.pkl"


# ============================================================
# 7. 不做表达层面聚合；给每个 signature 生成唯一 ID
# ============================================================
print(">>> [6/7] 不做表达层面聚合，给每个 signature 生成唯一 ID...")

signature_ids, sigmap = make_unique_signature_names(X_selected.columns)

X_selected_unique = X_selected.copy()
X_selected_unique.columns = signature_ids

print("  signature map 已写入 step1 bundle")


# ============================================================
# 8. 每个 signature 单独 TopK/BottomK 离散化
# ============================================================
print(f">>> [7/7] 每个 signature 单独做 Top{TOP_K}/Bottom{TOP_K} 离散化...")

final_df = discretize_topk(X_selected_unique, TOP_K)
final_df.index.name = "GeneSymbol"

bundle = {
    "discrete_matrix": final_df,
    "signature_map": sigmap,
    "metadata": {
        "run_id": DISEASE_NAME,
        "input_files": INPUT_978_FILES,
        "ols_weight_file": OLS_WEIGHT_FILE,
        "selected_gene_file": SELECTED_GENE_FILE,
        "final_gene_n": FINAL_GENE_N,
        "top_k": TOP_K,
        "top_k_ratio": TOP_K_RATIO,
    },
}
pd.to_pickle(bundle, BUNDLE_OUTPUT)

print("\n?? STEP1 完成！")
print(f"STEP1 bundle 保存至: {BUNDLE_OUTPUT}")

print("\n?? 体检报告")
print(f"最终 selected gene 数量: {final_df.shape[0]}")
print(f"signature 数量: {final_df.shape[1]}")
print(f"自动 TOP_K: {TOP_K}")
print(f"平均每个 signature 上调基因数: {(final_df == 1).sum(axis=0).mean():.1f}")
print(f"平均每个 signature 下调基因数: {(final_df == -1).sum(axis=0).mean():.1f}")

print("\n下一步 STEP2 应使用：")
print(f"--step1-bundle {BUNDLE_OUTPUT}")
