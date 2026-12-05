"""Recompute the registered historical paired counts and cell decoding evidence."""
import argparse
import importlib.util
from pathlib import Path
from rules import file_hash, read, save

HERE=Path(__file__).resolve().parent
VERIFICATION=HERE.parents[1]/"revision_04_7/verification"


def module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    table=VERIFICATION/"benchmark_records"
    synth=module("published_tabletop_recount", table/"recount.py")
    reports={}
    identities=[]
    for cohort in ("direct_assignment","evaluator_restoration"):
        rows,result=synth.recount(table/(cohort+".csv"))
        identities.append([(r["split"],r["index"],r["scene"],r["seed"]) for r in rows])
        reports[cohort]={k:result[k] for k in ("source_sha256","paired_error_completions","post_hoc_cluster_sign_flip","post_hoc_scene_exact_McNemar_two_sided_p","by_source_demo")}
    if identities[0]!=identities[1]:
        raise ValueError("Cohort roster identities differ")
    cells=VERIFICATION/"cell_evidence"
    decoder=module("published_cell_recount",cells/"verify.py")
    cell=decoder.analyze(read(cells/"records.json"))
    if cell!=read(cells/"results.json"):
        raise ValueError("Cell token evidence differs from its published recount")
    save(a.out,{"tabletop":reports,"cell":cell["pilot"],"cell_records_sha256":file_hash(cells/"records.json"),
                "interpretation":"Post-count paired analysis; ten source clusters. Cell draws repeatedly sampled four unique initial prompt arrays."})


if __name__=="__main__":
    main()

