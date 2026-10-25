"""FragVC-P disease-signature reversal application.

A disease up/down signature is scored against predicted drug-induced delta
profiles. The primary weighted score prioritizes compounds that down-regulate
disease-up genes and up-regulate disease-down genes. Optional connectivity and
direction-count scores support comparisons with established ranking procedures.
"""
from __future__ import annotations
import argparse, json, pickle, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

def discordance_ratio(delta_row: np.ndarray, up_idx: np.ndarray, down_idx: np.ndarray) -> float:
    """scFOCAL-style disease discordance ratio.

    The ratio counts perturbation genes changing opposite to the disease
    signature and divides by genes changing in the same direction. Zero
    perturbations are omitted from both counts.
    """
    up = np.asarray(delta_row, dtype=float)[up_idx]
    down = np.asarray(delta_row, dtype=float)[down_idx]
    discordant = int((up < 0).sum() + (down > 0).sum())
    concordant = int((up > 0).sum() + (down < 0).sum())
    return float(discordant / max(concordant, 1))

def canon(g):
    return str(g).upper().replace(".1", "")

def canonical_smiles(smiles: str) -> str:
    """Return a canonical parent SMILES when RDKit is available."""
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except Exception:
        return str(smiles)
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return str(smiles)
    try:
        mol = rdMolStandardize.FragmentParent(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
    except Chem.rdchem.MolSanitizeException as error:
        # Standardization failed, so this molecule is keyed on its unstandardized form and
        # will not match a standardized counterpart. Report it rather than matching silently.
        warnings.warn(f"standardization failed for {smiles!r}: {error}", RuntimeWarning, stacklevel=2)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--processed-h5',type=Path,required=True); p.add_argument('--modz-x1',type=Path,required=True); p.add_argument('--kpgt-table',type=Path,required=True); p.add_argument('--kpgt-module',type=Path,required=True); p.add_argument('--kpgt-checkpoint',type=Path,required=True); p.add_argument('--kpgt-repo',type=Path,required=True); p.add_argument('--landmark',type=Path,required=True); p.add_argument('--disease-json',type=Path,required=True); p.add_argument('--known-drugs',type=Path,required=True); p.add_argument('--out-dir',type=Path,required=True); p.add_argument('--device',default='cuda:0'); p.add_argument('--cell-lines',default='HCT116,HT29,CW2,NCIH508,SNU407'); p.add_argument('--signatures',default=None); p.add_argument('--top-genes',type=int,default=100); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--max-compounds',type=int,default=None); p.add_argument('--compound-seed',type=int,default=2026); p.add_argument('--output-all',action='store_true'); p.add_argument('--full-lincs-library',action='store_true', help='use all unique compounds in processed_h5, including those requiring runtime KPGT embedding'); p.add_argument('--output-stem',default='disease_reversal'); args=p.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    # Resolve the package from this repository's canonical ``src`` layout.
    package_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(package_root / "src"))
    from fragvc_p.inference import load_inferencer
    landmark=pd.read_csv(args.landmark); genes=[canon(x) for x in landmark.gene_symbol]; gi={g:i for i,g in enumerate(genes)}
    infer=load_inferencer(checkpoint_path=args.checkpoint,device=args.device,drug_feature_source='table_then_kpgt',kpgt_table_path=args.kpgt_table,kpgt_module=str(args.kpgt_module),kpgt_checkpoint_path=str(args.kpgt_checkpoint),kpgt_repo_path=str(args.kpgt_repo),modz_x1_path=args.modz_x1,landmark_csv=args.landmark,processed_h5_path=args.processed_h5)
    table=pickle.load(open(args.kpgt_table,'rb'))
    if args.full_lincs_library:
        import h5py
        with h5py.File(args.processed_h5, 'r') as h:
            raw_library={x.decode() if isinstance(x, bytes) else str(x) for x in h['canonical_smiles'][:]}
        # Normalize the processed-H5 strings with the same RDKit parent/uncharger
        # routine used for the KPGT cache; otherwise salt/tautomer formatting makes
        # nearly every precomputed embedding appear to be missing.
        smiles=sorted({canonical_smiles(x) for x in raw_library})
        print(f'full processed_h5 library: {len(smiles)} unique canonical compounds; runtime KPGT will fill table gaps', flush=True)
    else:
        smiles=list(table.keys())
    cells=[x.strip() for x in args.cell_lines.split(',')]; cells=[c for c in cells if c in infer.cell_baselines]
    # Runtime KPGT is much faster when missing compounds are embedded in batches
    # once, rather than triggering one model launch per SMILES during Dataset access.
    if args.full_lincs_library and getattr(infer.drug_feature_provider, 'runtime', None) is not None:
        provider = infer.drug_feature_provider
        missing_runtime = [s for s in smiles if s not in provider.precomputed and s not in provider.runtime_cache]
        for start in range(0, len(missing_runtime), 64):
            batch = missing_runtime[start:start + 64]
            values = provider.runtime.embed_smiles(batch)
            provider.runtime_cache.update(dict(zip(batch, values)))
            print(f'precomputed runtime KPGT {min(start+64, len(missing_runtime))}/{len(missing_runtime)}', flush=True)
    canonical_to_indices={}
    for idx,smi in enumerate(smiles):
        canonical_to_indices.setdefault(canonical_smiles(smi),[]).append(idx)
    if not cells: raise ValueError('No requested cell lines have LINCS baselines')
    raw_diseases=json.loads(args.disease_json.read_text())
    # Accept either the historical list-of-signatures format or one signature object.
    diseases=raw_diseases if isinstance(raw_diseases,list) else [raw_diseases]
    byid={x.get('id'):x for x in diseases}
    selected=[byid[x] for x in args.signatures.split(',')] if args.signatures else diseases
    known=json.loads(args.known_drugs.read_text())
    known_by_canonical={canonical_smiles(x['smiles']):x['name'] for x in known}
    if args.max_compounds is not None and args.max_compounds < len(smiles):
        # Keep every known compound that is present in the LINCS/KPGT table,
        # then add a deterministic background sample. This makes a fast,
        # reproducible pilot screen possible without changing the full-screen
        # default used by the existing IBD application.
        keep_known = [i for i, smi in enumerate(smiles) if canonical_smiles(smi) in known_by_canonical]
        rng = np.random.default_rng(args.compound_seed)
        remaining = np.array([i for i in range(len(smiles)) if i not in set(keep_known)], dtype=int)
        n_bg = max(0, int(args.max_compounds) - len(keep_known))
        chosen = rng.choice(remaining, size=min(n_bg, len(remaining)), replace=False).tolist()
        selected_indices = keep_known + chosen
        smiles = [smiles[i] for i in selected_indices]
        table = {s: table[s] for s in smiles}
        canonical_to_indices = {}
        for idx, smi in enumerate(smiles):
            canonical_to_indices.setdefault(canonical_smiles(smi), []).append(idx)
        print(f'compound pilot screen: {len(smiles)} rows ({len(keep_known)} known + {len(chosen)} background)', flush=True)
    # Predict once per cell; average across the requested LINCS cell contexts.
    pred=[]
    for i,c in enumerate(cells):
        print(f'predicting cell {c} ({i+1}/{len(cells)})',flush=True)
        pred.append(infer.predict_delta(smiles,c,batch_size=args.batch_size,num_workers=0))
    delta=np.mean(np.stack(pred,axis=0),axis=0)
    all_rows=[]
    for disease in selected:
        mapped_up=sorted([(canon(g),float(v)) for g,v in disease.get('up_genes',[]) if canon(g) in gi], key=lambda x: abs(x[1]), reverse=True)
        mapped_down=sorted([(canon(g),float(v)) for g,v in disease.get('down_genes',[]) if canon(g) in gi], key=lambda x: abs(x[1]), reverse=True)
        up=mapped_up[:args.top_genes]
        down=mapped_down[:args.top_genes]
        # Rank-based signed score is robust to absolute-scale differences across signatures.
        up_idx=np.array([gi[g] for g,v in up],int); down_idx=np.array([gi[g] for g,v in down],int)
        up_w=np.array([abs(v) for g,v in up],float); down_w=np.array([abs(v) for g,v in down],float); up_w/=max(up_w.sum(),1e-8); down_w/=max(down_w.sum(),1e-8)
        scores=delta[:,down_idx]@down_w-delta[:,up_idx]@up_w
        # scFOCAL counts concordant/discordant directions across the complete
        # mapped disease signature rather than the weighted top-gene subset.
        discordance_up_idx=np.array([gi[g] for g,v in mapped_up],int)
        discordance_down_idx=np.array([gi[g] for g,v in mapped_down],int)
        discordance_scores=np.array([discordance_ratio(row, discordance_up_idx, discordance_down_idx) for row in delta])
        discordance_top200_scores=np.array([discordance_ratio(row, up_idx, down_idx) for row in delta])
        all_up_w=np.array([abs(v) for g,v in mapped_up],float)
        all_down_w=np.array([abs(v) for g,v in mapped_down],float)
        all_up_w/=max(all_up_w.sum(),1e-8)
        all_down_w/=max(all_down_w.sum(),1e-8)
        reversal_all_scores=(delta[:,discordance_down_idx]@all_down_w-
                             delta[:,discordance_up_idx]@all_up_w)
        # Competition ranks preserve ties in the direction-count ratios rather
        # than breaking the top-100 boundary by arbitrary library input order.
        discordance_ranks=rankdata(-discordance_scores,method='min').astype(int)
        discordance_top200_ranks=rankdata(-discordance_top200_scores,method='min').astype(int)
        reversal_all_ranks=rankdata(-reversal_all_scores,method='min').astype(int)
        rev_order=np.argsort(-scores); rev_ranks=np.empty(len(scores),int); rev_ranks[rev_order]=np.arange(1,len(scores)+1)
        # Keep the top primary-score candidates and all explicitly annotated
        # reference drugs, without duplicate structure rows.
        keep=set(range(len(smiles)) if args.output_all else rev_order[:100].tolist())
        for csmi in known_by_canonical:
            keep.update(canonical_to_indices.get(csmi, []))
        for j in sorted(keep, key=lambda k: rev_ranks[k]):
            csm=canonical_smiles(smiles[j]); known_name=known_by_canonical.get(csm,'')
            all_rows.append(dict(signature_id=disease.get('id'),disease_name=disease.get('disease_name'),geo_id=disease.get('geo_id'),smiles=smiles[j],canonical_smiles=csm,reversal_score=float(scores[j]),rank_reversal=int(rev_ranks[j]),reversal_all_score=float(reversal_all_scores[j]),rank_reversal_all=int(reversal_all_ranks[j]),discordance_ratio=float(discordance_scores[j]),rank_discordance=int(discordance_ranks[j]),discordance_top200_ratio=float(discordance_top200_scores[j]),rank_discordance_top200=int(discordance_top200_ranks[j]),known_drug=known_name,n_up=len(up),n_down=len(down),n_all_up=len(mapped_up),n_all_down=len(mapped_down)))
    out=pd.DataFrame(all_rows).sort_values(['signature_id','rank_reversal']); out.to_csv(args.out_dir/f'{args.output_stem}_rankings.csv',index=False)
    summary=[]
    for sid,g in out.groupby('signature_id'):
        known_unique=g[g.known_drug!=''].drop_duplicates('known_drug')
        known_ranks={x.known_drug:int(x['rank_reversal']) for _,x in known_unique.iterrows()}
        top20_known=[name for name,rank in known_ranks.items() if rank <= 20]
        top100_known=[name for name,rank in known_ranks.items() if rank <= 100]
        summary.append({'signature_id':sid,'disease_name':g.disease_name.iloc[0],'geo_id':g.geo_id.iloc[0],'n_up':int(g.n_up.iloc[0]),'n_down':int(g.n_down.iloc[0]),'n_all_up':int(g.n_all_up.iloc[0]),'n_all_down':int(g.n_all_down.iloc[0]),'n_drugs':len(smiles),'n_known_drugs_matched':len(known_ranks),'top20_known':top20_known,'top100_known':top100_known,'known_ranks_reversal':known_ranks,'known_ranks_reversal_all':{x.known_drug:int(x['rank_reversal_all']) for _,x in known_unique.iterrows()},'known_ranks_discordance':{x.known_drug:int(x['rank_discordance']) for _,x in known_unique.iterrows()},'known_ranks_discordance_top200':{x.known_drug:int(x['rank_discordance_top200']) for _,x in known_unique.iterrows()}})
    (args.out_dir/f'{args.output_stem}_summary.json').write_text(json.dumps({'protocol':'CMap-style disease-signature reversal','cells':cells,'n_drugs':len(smiles),'signatures':summary,'checkpoint':str(args.checkpoint)},indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
