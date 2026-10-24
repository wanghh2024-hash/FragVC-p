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
# 0. Command-line arguments
# ============================================================
parser = argparse.ArgumentParser(
    description="STEP1: OLS inference + selected gene filtering + TopK discretization for Z-RGES."
)

parser.add_argument(
    "--run-id",
    required=True,
    help="Run name, written into the output file names, e.g. HCC_POSITIVE_VALIDATION or HCC_MODEL_PREDICTED"
)

parser.add_argument(
    "--input-files",
    nargs="+",
    required=True,
    help="One or more 978-gene Entrez delta-X CSV files. Rows are Entrez IDs, columns are signatures."
)

parser.add_argument(
    "--ols-weight-file",
    default=OLS_WEIGHT_FILE_DEFAULT,
    help="Broad L1000 OLS weight matrix"
)

parser.add_argument(
    "--selected-gene-file",
    default=SELECTED_GENE_FILE_DEFAULT,
    help="selected_genes.csv: a single column of gene symbols"
)

parser.add_argument(
    "--out-dir",
    default=OUT_DIR_DEFAULT,
    help="STEP1 output directory"
)

parser.add_argument(
    "--top-k-ratio",
    type=float,
    default=0.10,
    help="Fraction of genes taken as top and as bottom (default 0.10)"
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=1000,
    help="MyGene query batch size"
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
# 1. Helpers
# ============================================================
def read_selected_genes(path):
    """
    selected_genes.csv holds a single column of gene symbols.
    """
    s = pd.read_csv(path, header=None).iloc[:, 0]
    s = s.dropna().astype(str).str.strip()
    s = s[~s.isin(["", "GeneSymbol", "gene", "symbol", "GENE", "SYMBOL"])]
    return sorted(set(s.tolist()))


def map_entrez_to_symbol(entrez_ids):
    """
    Map the Entrez IDs of the OLS matrix to gene symbols.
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

    # Added by hand: MyGene does not return a symbol for this Entrez ID.
    mapping["79686"] = "SYNE3"

    return mapping


def rescue_selected_symbols_unique(missing_symbols, ols_symbols):
    """
    Strict alias rescue for symbols in selected_genes.csv that do not match the OLS gene
    universe directly.

    A rescue is accepted only when
        selected symbol -> MyGene current symbol or alias -> exactly one OLS symbol
    holds. Ambiguous rescues are rejected.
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

    Layout of the OLS matrix:
      first column  = OFFSET
      middle columns = the 978 landmark Entrez IDs
      last column   = the 11,350 inferred Entrez IDs

    The input is a difference, so the inference is
      inferred delta-X = W x delta-X
    and the OFFSET term is not added.
    """
    print(">>> reading the OLS weight matrix ...")
    W_raw = pd.read_csv(weight_file)
    W_raw.columns = W_raw.columns.astype(str)

    offset_col = W_raw.columns[0]
    inferred_gene_col = W_raw.columns[-1]

    print(f"  OFFSET column: {offset_col}")
    print(f"  inferred-gene column: {inferred_gene_col}")

    W_raw[inferred_gene_col] = W_raw[inferred_gene_col].astype(str)
    W_raw = W_raw.set_index(inferred_gene_col)

    Wcoef = W_raw.drop(columns=[offset_col])
    Wcoef.columns = Wcoef.columns.astype(str)
    Wcoef.index = Wcoef.index.astype(str)

    X_978.index = X_978.index.astype(str)

    common_lm = [g for g in Wcoef.columns if g in X_978.index]

    print(f"  genes in the input 978 matrix: {X_978.shape[0]}")
    print(f"  landmark columns in the OLS matrix: {Wcoef.shape[1]}")
    print(f"  landmark genes in common: {len(common_lm)}")

    if len(common_lm) < 900:
        raise ValueError(
            "Too few landmark genes in common. Check that the row names of the 978 matrix and the "
            "column names of the OLS matrix are both Entrez IDs."
        )

    X_use = X_978.loc[common_lm].astype(np.float32)
    W_use = Wcoef[common_lm].astype(np.float32)

    print(">>> inferring 11,350 genes: inferred delta-X = W x delta-X, without OFFSET ...")
    Y_inf = W_use.to_numpy(dtype=np.float32) @ X_use.to_numpy(dtype=np.float32)

    Y_inf = pd.DataFrame(
        Y_inf,
        index=W_use.index.astype(str),
        columns=X_use.columns
    )

    # Where an inferred gene duplicates a measured landmark, keep the measured value.
    Y_inf = Y_inf.loc[~Y_inf.index.isin(X_use.index)]

    X_full = pd.concat([X_use, Y_inf], axis=0)
    X_full = X_full[~X_full.index.duplicated(keep="first")]

    print(f"  Entrez genes after merging: {X_full.shape[0]}")

    return X_full


def make_unique_signature_names(columns):
    """
    Accepts two column formats.

    1. Plain input:
       column = Compound_ID
       Duplicates become Compound_ID__sig1, Compound_ID__sig2 and so on.

    2. Positive-control validation input:
       column = Compound_ID@@SIG@@cell_line@@sigN@@match_method
       Signature_ID = the column as given
       Compound_ID  = the part before @@SIG@@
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
    df: gene symbols x signature IDs, holding continuous delta-X values.
    Returns: gene symbols x signature IDs, holding -1, 0 or 1.
    """
    out = pd.DataFrame(0, index=df.index, columns=df.columns, dtype=np.int8)

    for col in df.columns:
        s = df[col].dropna()

        if s.shape[0] < 2 * k:
            raise ValueError(f"{col} has {s.shape[0]} usable genes, fewer than 2*k={2 * k}")

        top = s.nlargest(k).index
        bottom = s.nsmallest(k).index

        out.loc[top, col] = 1
        out.loc[bottom, col] = -1

    return out


# ============================================================
# 2. Read the 978-gene delta-X matrices and concatenate them column-wise
# ============================================================
print(f">>> [1/7] reading the 978-gene delta-X matrices for {DISEASE_NAME} ...")

df_list = []

for f in INPUT_978_FILES:
    if not os.path.exists(f):
        print(f"[warn] file not found: {f}")
        continue

    df = pd.read_csv(f, index_col=0)
    df.index = df.index.astype(str)
    df = df.apply(pd.to_numeric, errors="coerce")

    print(f"  {os.path.basename(f)}: {df.shape[0]} genes × {df.shape[1]} signatures")
    df_list.append(df)

if len(df_list) == 0:
    raise FileNotFoundError("No 978-gene delta-X file could be read.")

# Concatenate only. Signatures are not aggregated per compound here.
combined_978 = pd.concat(df_list, axis=1)

# Merge duplicate row names. This collapses repeated Entrez genes, not compounds.
combined_978 = combined_978.groupby(combined_978.index).mean()

print(f"  after concatenation: {combined_978.shape[0]} genes x {combined_978.shape[1]} signatures")


# ============================================================
# 3. OLS inference: 978 measured genes to 11,350 inferred genes, then merged
# ============================================================
print(">>> [2/7] inferring 11,350 genes with the OLS weights ...")
X_full_entrez = infer_11350_from_978_delta(combined_978, OLS_WEIGHT_FILE)


# ============================================================
# 4. Entrez ID → GeneSymbol
# ============================================================
print(">>> [3/7] mapping Entrez IDs to gene symbols ...")
entrez2symbol = map_entrez_to_symbol(X_full_entrez.index)

X_full_symbol = X_full_entrez.copy()
X_full_symbol.index = X_full_symbol.index.map(lambda x: entrez2symbol.get(str(x), np.nan))
X_full_symbol = X_full_symbol.dropna()
X_full_symbol.index = X_full_symbol.index.astype(str)

# Merge duplicate gene symbols.
X_full_symbol = X_full_symbol.groupby(X_full_symbol.index).mean()

ols_symbols = set(X_full_symbol.index.astype(str))

print(f"  genes after symbol mapping: {X_full_symbol.shape[0]}")


# ============================================================
# 5. Read the selected genes and apply strict unique alias rescue
# ============================================================
print(">>> [4/7] reading selected_genes.csv and applying strict unique alias rescue ...")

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
    raise ValueError("Fewer than 1,000 genes remain in selected genes intersected with the "
                     "L1000-OLS gene universe. Check selected_genes or the symbol mapping.")

# Mapping and rescue statistics are kept in memory; STEP1 writes only step1_bundle.pkl.
missing_after_mapping = sorted(selected_symbols_mapped - ols_symbols)
print(f"  missing after mapping: {len(missing_after_mapping)}")


# ============================================================
# 6. Set TopK from the final gene universe and name the output file accordingly
# ============================================================
print(">>> [5/7] building the final selected gene universe and setting TopK ...")

FINAL_GENE_N = len(common_selected)
TOP_K = int(round(FINAL_GENE_N * TOP_K_RATIO))

if TOP_K < 50:
    raise ValueError(f"TOP_K={TOP_K} is too small: the final gene universe is too short.")

print(f"  Final selected ∩ L1000-OLS genes: {FINAL_GENE_N}")
print(f"  Auto TOP_K = round({FINAL_GENE_N} × {TOP_K_RATIO}) = {TOP_K}")

X_selected = X_full_symbol.loc[common_selected].copy()
X_selected.index.name = "GeneSymbol"

BUNDLE_OUTPUT = f"{OUT_DIR}/L1000_{DISEASE_NAME}_OLS_Selected{FINAL_GENE_N}_step1_bundle.pkl"


# ============================================================
# 7. No aggregation at the expression level; give every signature a unique ID
# ============================================================
print(">>> [6/7] assigning a unique ID to every signature, without aggregating ...")

signature_ids, sigmap = make_unique_signature_names(X_selected.columns)

X_selected_unique = X_selected.copy()
X_selected_unique.columns = signature_ids

print("  signature map written into the STEP1 bundle")


# ============================================================
# 8. Discretize each signature separately into its top-K and bottom-K genes
# ============================================================
print(f">>> [7/7] discretizing each signature into top {TOP_K} and bottom {TOP_K} ...")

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

print("\nSTEP1 complete.")
print(f"STEP1 bundle written to: {BUNDLE_OUTPUT}")

print("\nSummary")
print(f"selected genes: {final_df.shape[0]}")
print(f"signatures: {final_df.shape[1]}")
print(f"TOP_K: {TOP_K}")
print(f"mean upregulated genes per signature: {(final_df == 1).sum(axis=0).mean():.1f}")
print(f"mean downregulated genes per signature: {(final_df == -1).sum(axis=0).mean():.1f}")

print("\nSTEP2 should then use:")
print(f"--step1-bundle {BUNDLE_OUTPUT}")
