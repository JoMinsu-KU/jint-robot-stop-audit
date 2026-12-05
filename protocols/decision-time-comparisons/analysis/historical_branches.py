"""Check historic branch evidence and, optionally, link all 106 stops to modern traces."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from rules import digest, file_hash, read, save

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from check_continuations import verify
from continuation_search import ACTIONS, evidence


def verify_sources(work):
    public=STUDY/"revision_04/diagnostics/public_budget"
    source_rows,_=evidence(STUDY,public)
    registered=read(work/"manifest.json")
    if source_rows!=registered["roster"] or registered["public_cases_sha256"]!=file_hash(public/"all_stops.json"):
        raise ValueError("Independent historical sources and rerun manifest differ")
    summary,files=verify(work)
    verified=0
    for row in source_rows:
        if row["allowed_steps"]>=29:continue
        lane,i=row["cohort"],row["index"]
        for path in sorted((public/"runs"/lane).glob(f"{i:04}_*.json")):
            old=read(path)
            sequence=("observe",)*old["leading_observations"] + ((old["object"],) if old["object"] else ())
            name="".join(str(ACTIONS.index(a)) for a in sequence)
            actual=read(work/"cases"/f"{lane}_{i:04}"/(name+".json"))
            if tuple(actual["program"])!=sequence or (old["index"],old["condition"])!=(i,lane) or old["started"]>old["ended"]:
                raise ValueError("Historical short-horizon identity/timing mismatch")
            if any(actual[k]!=old[k] for k in ("status","branch","first_step","steps","complete","end_step")):
                raise ValueError("Historical physical/view/receipt fields differ")
            verified+=1
    if verified!=863:raise ValueError("Expected 863 independently matched short-horizon programs")
    return source_rows,dict(summary,independently_matched_program_fields=verified,search_archive_digest=digest(files))


def compare_current(source_rows,work,episodes,branches):
    counts=Counter()
    for row in source_rows:
        lane,i=row["cohort"],row["index"]
        cohort,split={"frozen_error":("direct","error"),"sync_error":("refreshed","error"),"open_clean":("refreshed","clean")}[lane]
        path=episodes/"base"/cohort/split/"500"/f"episode_{i:04}.json"
        ep=read(path)
        stop=ep["decisions"][-1]
        if ep["termination"]!="stop" or stop["action"]["tool"]!="stop" or stop["j"]<=1:
            raise ValueError("Historical later stop absent")
        if stop["branch_sha256"]!=row["verified_branch_sha256"] or (13-stop["j"],500-stop["start"])!=(row["allowed_calls"],row["allowed_steps"]):
            raise ValueError("Historical stop state or residual budget differs")
        b=read(branches/(ep["id"]+f'_{stop["j"]:02}.json'))
        old=read(work/"cases"/f"{lane}_{i:04}"/"stop.json")
        if (b["episode_hash"],b["branch"],b["label"])!=(file_hash(path),row["verified_branch_sha256"],old["label"]):
            raise ValueError("Independent decision-time labels disagree")
        counts[lane]+=1
    if counts!=Counter(frozen_error=54,sync_error=51,open_clean=1):
        raise ValueError("Later-stop contributions differ")
    return dict(counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical-work",type=Path,required=True)
    p.add_argument("--episodes",type=Path)
    p.add_argument("--branches",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows,out=verify_sources(a.historical_work)
    if bool(a.episodes)!=bool(a.branches):p.error("Supply both current episodes and current branches")
    if a.episodes:out["cross_driver_matches"]=compare_current(rows,a.historical_work,a.episodes,a.branches)
    if a.out.exists():
        if read(a.out)!=out:raise ValueError("Historical acceptance receipt differs")
    else:save(a.out,out)


if __name__=="__main__":
    main()

