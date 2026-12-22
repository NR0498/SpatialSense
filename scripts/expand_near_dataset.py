"""Expand only from the frozen REAL275 candidate cache; never repeat eligibility scanning."""
import argparse
from collections import Counter
import csv,json,random,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from perception import dataset_real275 as adapter

AUDIT=Path("data/near-expansion-audit")

def read_rows(root):
    with (Path(root)/"ground_truth.csv").open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

def cached():
    return json.loads(Path("data/real275-processed/candidates.json").read_text())

def survey():
    output=AUDIT/"survey"
    output.mkdir(exist_ok=False)
    near=[r for r in cached() if r["true_distance_m"]<1]
    frames={}
    for r in near: frames.setdefault(r["source_frame"],[]).append(r)
    manifest=[]
    ordered=sorted(frames)
    for page,start in enumerate(range(0,len(ordered),80),1):
        subset=ordered[start:start+80]
        canvas=Image.new("RGB",(2000,1360),"white")
        for index,frame in enumerate(subset):
            with Image.open(Path("data/real_test")/frame) as im: pic=im.convert("RGB")
            d=ImageDraw.Draw(pic)
            for r in frames[frame]:
                d.rectangle([r[k] for k in ("x1","y1","x2","y2")],outline="red",width=3)
            pic=pic.resize((200,150))
            x,y=index%10*200,index//10*170
            canvas.paste(pic,(x,y))
            ImageDraw.Draw(canvas).text((x,y+150),frame.replace("_color.png",""),fill="black")
        name=f"survey-{page:02d}.jpg"
        canvas.save(output/name,quality=92)
        manifest.append(dict(page=name,frames=subset))
    adapter.write_json(output/"manifest.json",manifest)
    provisional=[r for r in near if r["scene_type"]=="normal"]
    adapter.write_json(output/"provisional-normal.json",provisional)
    for i,r in enumerate(provisional):
        with Image.open(Path("data/real_test")/r["source_frame"]) as im: pic=im.convert("RGB")
        ImageDraw.Draw(pic).rectangle([r[k] for k in ("x1","y1","x2","y2")],outline="red",width=3)
        pic.save(output/f"normal-candidate-{i+1}.jpg")
    print("Survey pages",len(manifest),"provisional normal",[(r["scene_id"],r["object_category"]) for r in provisional])

def select_extra(candidates, existing, difficulty, count=10, seed=42):
    """Existing eligibility is frozen in candidates; selection adds only range/uniqueness/gaps."""
    rng=random.Random(seed)
    old_ids={r["scene_id"] for r in existing}
    occupied=[r["source_frame"] for r in existing if r.get("source_dataset")=="real275"]
    eligible,exclusions=[],[]
    for r in sorted(candidates,key=lambda r:(r["scene_id"],r["object_category"])):
        reason=None
        if r["true_distance_m"]>=1: reason="far_range"
        elif r["scene_id"] in old_ids: reason="already_in_combined"
        elif r["source_frame"] not in difficulty: reason="not_visually_reviewed"
        else:
            scene,frame=r["source_frame"].split("/")
            number=int(frame[:4])
            gaps=[abs(number-int(Path(f).name[:4])) for f in occupied if f.split("/")[0]==scene]
            if gaps and min(gaps)<10: reason="gap_under_10_from_existing"
        if reason:
            exclusions.append(dict(scene_id=r["scene_id"],object_category=r["object_category"],reason=reason))
        else: eligible.append(r)
    selected=[];counts=Counter();scene_counts=Counter()
    # Prefer visually normal candidates first, then balance categories/capture scenes.
    while eligible and len(selected)<count:
        pool=list(eligible)
        best=min(0 if difficulty[r["source_frame"]]["scene_type"]=="normal" else 1 for r in pool)
        pool=[r for r in pool if (0 if difficulty[r["source_frame"]]["scene_type"]=="normal" else 1)==best]
        m=min(counts[r["object_category"]] for r in pool)
        pool=[r for r in pool if counts[r["object_category"]]==m]
        m=min(scene_counts[r["source_frame"].split("/")[0]] for r in pool)
        pool=[r for r in pool if scene_counts[r["source_frame"].split("/")[0]]==m]
        pick=dict(rng.choice(pool));selected.append(pick)
        counts[pick["object_category"]]+=1;scene_counts[pick["source_frame"].split("/")[0]]+=1
        remaining=[]
        for r in eligible:
            same=r["source_frame"].split("/")[0]==pick["source_frame"].split("/")[0]
            gap=abs(int(Path(r["source_frame"]).name[:4])-int(Path(pick["source_frame"]).name[:4]))
            if same and gap<10:
                exclusions.append(dict(scene_id=r["scene_id"],object_category=r["object_category"],
                                       reason="selected_same_frame_or_gap_under_10",against=pick["scene_id"],frame_gap=gap))
            else: remaining.append(r)
        eligible=remaining
    return selected,exclusions

def build():
    out=Path("data/real275-near-additions")
    if out.exists(): raise FileExistsError(out)
    review=json.loads((AUDIT/"difficulty-survey.json").read_text())
    candidates=cached();existing=read_rows("data/combined-processed")
    rows,exclusions=select_extra(candidates,existing,review["frames"])
    out.mkdir()
    shutil.copy2("data/real275-processed/candidates.json",out/"source-candidates.json")
    shutil.copy2("data/real275-processed/candidate_exclusions.json",out/"original-eligibility-exclusions.json")
    sources={}
    for r in rows:
        r["scene_type"]=review["frames"][r["source_frame"]]["scene_type"]
        r["difficulty_method"]="visual_review"
        image=Path("data/real_test")/r["source_frame"]
        paths=adapter.frame_paths(image,"data/gts/real_test","real_test")
        r["image_path"]="images/"+r["scene_id"]+".png"
        r["depth_path"]="depth/"+r["scene_id"]+".npy"
        (out/"images").mkdir(exist_ok=True);(out/"depth").mkdir(exist_ok=True)
        shutil.copy2(image,out/r["image_path"])
        with Image.open(paths["depth"]) as im: depth,method=adapter.decode_depth(np.asarray(im))
        if method!=r["depth_decoding"]: raise ValueError("Depth encoding changed")
        np.save(out/r["depth_path"],depth,allow_pickle=False)
        for p in paths.values():
            if p.exists(): sources[str(p)]=adapter.sha256(p)
    adapter.write_table(out/"ground_truth.csv",rows)
    adapter.previews(rows,out)
    pairs=[]
    all_real=[r for r in existing if r.get("source_dataset")=="real275"]+rows
    for row in rows:
        same=[r for r in all_real if r["scene_id"]!=row["scene_id"] and
              r["source_frame"].split("/")[0]==row["source_frame"].split("/")[0]]
        pairs.append(dict(scene_id=row["scene_id"],minimum_gap=min(
            [abs(int(Path(row["source_frame"]).name[:4])-int(Path(r["source_frame"]).name[:4])) for r in same],default=None)))
    adapter.write_json(out/"selection-audit.json",dict(seed=42,requested=10,selected=len(rows),
        algorithm="random.Random(42).choice on sorted cache; prefer visually normal, then balance category and capture scene",
        eligibility="unchanged frozen dataset_real275.scan candidate cache; no rescanning",
        cache_sha256=adapter.sha256("data/real275-processed/candidates.json"),
        total_cached_candidates=len(candidates),near_candidates=sum(r["true_distance_m"]<1 for r in candidates),
        exclusions=exclusions,selected_scene_ids=[r["scene_id"] for r in rows],frame_gaps=pairs,
        remaining_pool_notes="Selection stops at requested count; remaining eligible targets are unselected, not rejected",
        difficulty_survey_sha256=adapter.sha256(AUDIT/"difficulty-survey.json")))
    adapter.write_json(out/"manifest.json",dict(state="built",count=len(rows),seed=42,source_sha256=sources,
        ground_truth_sha256=adapter.sha256(out/"ground_truth.csv")))
    print("New rows:",[(r["scene_id"],r["object_category"],r["true_distance_m"],r["scene_type"]) for r in rows])

def append():
    out=Path("data/combined-near-expanded")
    if out.exists(): raise FileExistsError(out)
    roots=[("original58",Path("data/combined-processed")),("near_additions",Path("data/real275-near-additions"))]
    for _,root in roots:
        if json.loads((root/"manifest.json").read_text())["state"]!="approved": raise ValueError("Unreviewed input")
    rows=[];hashes={}
    for prefix,root in roots:
        hashes[prefix]=adapter.sha256(root/"ground_truth.csv")
        for r in read_rows(root):
            for key in ("image_path","depth_path"):
                source=(root/r[key]).resolve()
                if not source.is_relative_to(root.resolve()): raise ValueError("Unsafe source path")
                target=out/prefix/r[key];target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,target);r[key]=target.relative_to(out).as_posix()
            rows.append(r)
    if len({r["scene_id"] for r in rows})!=len(rows): raise ValueError("Duplicate frame")
    adapter.write_table(out/"ground_truth.csv",rows)
    adapter.write_json(out/"manifest.json",dict(state="approved",count=len(rows),source_table_sha256=hashes,
        ground_truth_sha256=adapter.sha256(out/"ground_truth.csv"),
        near_count=sum(float(r["true_distance_m"])<1 for r in rows),far_count=sum(float(r["true_distance_m"])>=1 for r in rows)))
    print("Expanded rows:",len(rows))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("command",choices=["survey","build","append"])
    {"survey":survey,"build":build,"append":append}[p.parse_args().command]()

