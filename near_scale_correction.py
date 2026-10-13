"""Offline distance-aware scale calibration, with strictly disjoint test scoring."""
import argparse
from collections import Counter
from copy import deepcopy
import csv,json,math,random,statistics
from pathlib import Path
import scale_correction as legacy
from evaluate import report
from perception.dataset_real275 import sha256,write_json
from scripts.scale_report import group_table,overall_table,fmt,pct

SENSORS=legacy.SENSORS+("structure_sensor",)
NEAR_CALIBRATION_COUNT=6


def bucket(row):
    return "near" if row["true_distance_m"]<1.0 else "far"


def split_results(results,seed=42,near_count=NEAR_CALIBRATION_COUNT):
    legacy.validate_results(results,SENSORS)
    if near_count<2: raise ValueError("Request at least two near calibration points")
    near=sorted([r for r in results if bucket(r)=="near"],key=lambda r:r["scene_id"])
    far=[r for r in results if bucket(r)=="far"]
    if not near or not far: raise ValueError("Both distance buckets are required")
    valid=[r for r in near if r["status"]=="ok"]
    # Preserve at least one valid near test point, even for a sparse bucket.
    n=min(near_count,max(0,len(valid)-1))
    near_cal=random.Random(seed).sample(valid,n)
    # This calls the original algorithm, including its per-sensor 2-sample quota.
    far_cal,_=legacy.split_results(far,seed,sensors=SENSORS)
    calibration=sorted(near_cal+far_cal,key=lambda r:r["scene_id"])
    ids={r["scene_id"] for r in calibration}
    test=[r for r in results if r["scene_id"] not in ids]
    if not any(bucket(r)=="near" for r in test) or not any(bucket(r)=="far" for r in test):
        raise ValueError("Both buckets need held-out targets")
    return calibration,test


def fit_scale_factors(calibration):
    legacy.validate_results(calibration,SENSORS)
    if any(r["status"]!="ok" for r in calibration): raise ValueError("Invalid calibration row")
    near=[r for r in calibration if bucket(r)=="near"]
    far=[r for r in calibration if bucket(r)=="far"]
    far_factors=legacy.fit_scale_factors(far,sensors=SENSORS)
    far_factors.update(scope="Far bucket only; per-sensor factors; mixed dataset references",
                       distance_convention="camera-axis Z; SUN box-p10 or REAL object-origin pose Z")
    near_samples=[r["true_distance_m"]/r["prediction"]["front_surface_distance_m"] for r in near]
    # There is no independent near fallback pool: use identity if pooled fitting
    # itself has fewer than 2 points. Never borrow far or test-set ratios.
    enough=len(near_samples)>=2
    near_factor=statistics.median(near_samples) if enough else 1.0
    points=[]
    for r in calibration:
        points.append(dict(scene_id=r["scene_id"],sensor_type=r["sensor_type"],
            source_dataset=r.get("source_dataset","unknown"),object_category=r["object_category"],
            scene_type=r["scene_type"],distance_reference=r.get("distance_reference","box_depth_p10"),
            distance_bucket=bucket(r),reference_distance_m=r["true_distance_m"],
            predicted_distance_m=r["prediction"]["front_surface_distance_m"],
            reference_over_prediction=r["true_distance_m"]/r["prediction"]["front_surface_distance_m"]))
    return dict(schema_version=1,near=dict(scale_factor=near_factor,calibration_count=len(near),
        calibration_scene_ids=[r["scene_id"] for r in near],pooled_across="all sensors and source datasets",
        global_fallback_value=near_factor if enough else None,used_fallback=not enough,
        fallback_reason=None if enough else "fewer_than_2_pooled_near_points_identity_no_fit",
        limitation="Small pooled sample; no sensor-specific near calibration."),
        far=far_factors,calibration_scene_ids=[r["scene_id"] for r in calibration],calibration_samples=points,
        bucket_definition="REFERENCE distance: near <1m, far >=1m",
        routing_limitation="Oracle reference-bucket evaluation, not deployable routing from RGB predictions alone.",
        application="Only held-out prediction.front_surface_distance_m is scaled; camera XYZ remains raw.")


def apply_test_correction(test,factors):
    if {r["scene_id"] for r in test}&set(factors["calibration_scene_ids"]):
        raise ValueError("Calibration/test leakage")
    corrected=deepcopy(test)
    for r in corrected:
        if r["status"]!="ok": continue
        b=bucket(r)
        entry=factors["near"] if b=="near" else factors["far"]["per_sensor"][r["sensor_type"]]
        scale=entry["scale_factor"]
        if not math.isfinite(scale) or scale<=0: raise ValueError("Invalid scale")
        before=r["prediction"]["front_surface_distance_m"]
        after=before*scale
        if not math.isfinite(after) or after<=0: raise ValueError("Invalid corrected distance")
        r["prediction"]["front_surface_distance_m"]=after
        r["distance_correction"]=dict(raw_front_surface_distance_m=before,scale_factor=scale,
            distance_bucket=b,bucket_selected_from="reference_distance_m",
            used_fallback=entry.get("used_fallback",entry.get("used_global_fallback",False)),
            scope="distance only; raw XYZ and confidence unchanged")
        r.update(absolute_error_m=abs(after-r["true_distance_m"]),
                 relative_error=abs(after-r["true_distance_m"])/r["true_distance_m"])
    return corrected


def metrics(rows):
    # Use original metric helpers, augment every group with exact fractions.
    output=legacy.summarize_test(rows)
    def visit(value):
        if isinstance(value,dict):
            if "targets" in value and "percent_within_10" in value: return legacy.add_fractions(value)
            return {k:visit(v) for k,v in value.items()}
        return value
    return visit(output)


def compare(raw,corrected,prefix=""):
    rows=[]
    for key,value in raw.items():
        path=f"{prefix}/{key}".lstrip("/")
        other=corrected[key]
        if isinstance(value,dict): rows.extend(compare(value,other,path))
        else:
            numeric=isinstance(value,(float,int)) and isinstance(other,(float,int))
            rows.append(dict(metric=path,raw=value,corrected=other,delta=other-value if numeric else None))
    return rows


def verdict(raw,corrected):
    keys=("median_absolute_error_m","median_relative_error")
    if any(raw[k] is None or corrected[k] is None for k in keys):
        return "Cannot assess: no valid near test predictions."
    better=[corrected[k]<raw[k]-1e-12 for k in keys]
    hits_better=corrected["percent_within_10"]>raw["percent_within_10"]+1e-12
    if corrected["percent_within_10"]==100:
        return "Closes the 10% accuracy gap on this held-out sample; external validation is still required."
    if all(better) and hits_better:
        return "Partially closes the gap: both median errors fall and within-10% improves, but misses remain."
    if not any(better) and not hits_better:
        return "Does not help on the primary metrics: no improvement in either median error or within-10%."
    return "Mixed result: improvements are not consistent across median absolute error, median relative error and within-10%; the gap is not closed."


def run_experiment(results,seed=42,near_count=NEAR_CALIBRATION_COUNT):
    cal,test=split_results(results,seed,near_count)
    factors=fit_scale_factors(cal)
    raw=legacy.rescore_raw(test)
    corrected=apply_test_correction(raw,factors)
    summaries={"raw_test":metrics(raw),"corrected_test":metrics(corrected)}
    split=dict(seed=seed,near_requested_calibration_count=near_count,sensor_order=list(SENSORS),
        algorithm="Independent random.Random(seed) for each bucket; sorted IDs; pooled near sample; 2 per sensor far sample",
        eligibility="ok finite positive predictions only; all failures stay in test; no error/IoU filtering",
        source_count=len(results),calibration_count=len(cal),test_count=len(test),
        calibration_scene_ids=[r["scene_id"] for r in cal],test_scene_ids=[r["scene_id"] for r in test],
        failed_test_scene_ids=[r["scene_id"] for r in test if r["status"]!="ok"],
        by_bucket={b:dict(calibration_scene_ids=[r["scene_id"] for r in cal if bucket(r)==b],
                         test_scene_ids=[r["scene_id"] for r in test if bucket(r)==b],
                         calibration_sources=dict(Counter(r.get("source_dataset","unknown") for r in cal if bucket(r)==b)))
                   for b in ("near","far")})
    factors["seed"]=seed
    return dict(split=split,scale_factors=factors,raw_test_results=raw,corrected_test_results=corrected,
                summaries=summaries,comparison=compare(summaries["raw_test"],summaries["corrected_test"]),
                near_verdict=verdict(summaries["raw_test"]["by_distance_bucket"]["near"],
                                     summaries["corrected_test"]["by_distance_bucket"]["near"]))


def render_report(e):
    raw,corrected=e["summaries"]["raw_test"],e["summaries"]["corrected_test"]
    split,factors=e["split"],e["scale_factors"]
    lines=["# Near-range-aware scale-correction benchmark","",
        f'{split["source_count"]} input targets; {split["calibration_count"]} calibration; {split["test_count"]} held-out.',
        "**"+e["near_verdict"]+"**","",
        "## Near and far, side by side","",
        "| Metric | Near raw | Near corrected | Far raw | Far corrected |","|---|---:|---:|---:|---:|"]
    labels=[("targets","Targets"),("valid_predictions","Valid predictions"),
            ("median_absolute_error_m","Median absolute error, m"),
            ("median_relative_error","Median relative error"),
            ("percent_within_10","Within 10%, all targets"),
            ("percent_within_10_valid_only","Within 10%, valid only")]
    for key,label in labels:
        values=[]
        for b in ("near","far"):
            for summary in (raw,corrected):
                value=summary["by_distance_bucket"][b][key]
                values.append(pct(value*100 if key=="median_relative_error" and value is not None else value)
                    if key=="median_relative_error" or key.startswith("percent") else fmt(value,0 if key in ("targets","valid_predictions") else 3))
        lines.append("| "+label+" | "+" | ".join(values)+" |")
    lines+=["","Both versions score identical held-out targets. Failures count against all-target success; medians use valid predictions only.",
        "Bucket membership uses reference Z (<1 m versus >=1 m), including during test-factor routing.",
        "This is an oracle-bucket retrospective experiment. A robot cannot use unknown reference depth to choose its factor; a separate routing strategy must be validated before deployment.","",
        "## Protocol and factors","",
        "Two independent Python random.Random(42) streams operate on sorted scene IDs, one for each distance bucket.",
        f'Near requests {split["near_requested_calibration_count"]} calibration points, pooled across sensors/sources, retaining at least one valid near test point.',
        "Far uses the existing two-per-sensor sampling and median(reference/prediction) implementation unchanged, with structure_sensor added to the sensor order.",
        "Far sensors with fewer than two calibration points use the median of all FAR calibration ratios, never near/test ratios.",
        "The pooled near factor requires two valid points. If even that pool is smaller, correction stays at identity 1.0 and is explicitly logged as unfitted; no far/test borrowing.",
        "Only calibration ratios fit scales. Only test distances are corrected; XYZ, boxes and confidence remain raw.","",
        f'Near pooled scale: **{factors["near"]["scale_factor"]:.9f}**, fitted from **{factors["near"]["calibration_count"]}** points. Sources: {split["by_bucket"]["near"]["calibration_sources"]}.',
        "This small pool cannot estimate reliable separate near factors per sensor.","",
        "| Far sensor | Calibration count | Scale | Bucket-global fallback |","|---|---:|---:|---|"]
    for sensor,value in factors["far"]["per_sensor"].items():
        lines.append(f'| {sensor} | {value["calibration_count"]} | {value["scale_factor"]:.9f} | {value["used_global_fallback"]} |')
    lines += ["",f'Far global fallback: {factors["far"]["global_fallback_value"]:.9f}; fallback sensors: {factors["far"]["fallback_sensors"] or "none"}.',
        f'Near fallback: {factors["near"]["fallback_reason"] or "none"}.',"","## Overall comparison",""]+overall_table(raw["overall"],corrected["overall"])
    for field,title in [("by_distance_bucket","Distance buckets"),("by_source_dataset","Dataset"),
        ("by_sensor_type","Sensor"),("by_object_category","Category"),("by_scene_type","Difficulty"),
        ("by_distance_reference","Reference method"),("by_box_overlap","Box-overlap diagnostic")]:
        lines+=["","## "+title,""]+group_table(raw[field],corrected[field])
    joint={}
    for source,groups in raw["by_source_dataset_and_distance_bucket"].items():
        for b,m in groups.items(): joint[source+"/"+b]=m
    other={source+"/"+b:m for source,groups in corrected["by_source_dataset_and_distance_bucket"].items() for b,m in groups.items()}
    lines+=["","## Dataset and distance together",""]+group_table(joint,other)
    lines+=["","## Calibration points (fitting inputs, not corrected evaluation)","",
        "| Scene | Bucket | Source | Sensor | Reference m | Raw m | Ratio |","|---|---|---|---|---:|---:|---:|"]
    for p in factors["calibration_samples"]:
        lines.append(f'| {p["scene_id"]} | {p["distance_bucket"]} | {p["source_dataset"]} | {p["sensor_type"]} | {p["reference_distance_m"]:.6f} | {p["predicted_distance_m"]:.6f} | {p["reference_over_prediction"]:.9f} |')
    lines+=["","## Every held-out target","",
        "| Scene | Bucket | Source | Status | Reference m | Raw m | Corrected m | Raw abs m | Corrected abs m |",
        "|---|---|---|---|---:|---:|---:|---:|---:|"]
    corrected_by={r["scene_id"]:r for r in e["corrected_test_results"]}
    for r in e["raw_test_results"]:
        c=corrected_by[r["scene_id"]]
        lines.append(f'| {r["scene_id"]} | {bucket(r)} | {r["source_dataset"]} | {r["status"]} | {fmt(r["true_distance_m"])} | {fmt(r["prediction"].get("front_surface_distance_m"))} | {fmt(c["prediction"].get("front_surface_distance_m"))} | {fmt(r["absolute_error_m"])} | {fmt(c["absolute_error_m"])} |')
    lines+=["","## Near expansion and unresolved confounds","",
        "Ten new near-range frames were selected only from the frozen 4,038-candidate cache: no scan or eligibility-rule rebuild.",
        "The cache contains 1,667 near targets across 1,255 frames. All 16 contact sheets were visually reviewed; seven provisional normal candidates also received full-resolution review.",
        "Normal near REAL275 frames found: **0** under the unchanged checkpoint-05 scene-level clutter rubric. All ten additions are hard.",
        "Thus there are 22 near and 46 far targets before splitting. Extra coverage does not separate range from clutter.",
        "Seeded selection prefers normal frames if found, then balances category/capture scene, enforcing frame gaps >=10 from original and newly selected REAL frames.",
        "All ten new targets were separately reviewed with boxes before inclusion; audit files record candidate/exclusion IDs, gaps, reviewer and hashes.",
        "Multiple frames still show the same objects/capture scenes across calibration and test. Frame disjointness is not independence by physical scene.",
        "SUN references use inset-box measured depth p10; REAL uses object-origin pose Z. The model predicts front-surface p10. Pooled calibration mixes these definitions.",
        "All prior targets had already been examined in earlier development experiments; this is not a fresh external validation set.",
        "Correction: the original scale calibration was not entirely far-range. Its saved inputs include near references 0.639 m and 0.937 m; the old test contained three near targets. It lacked a dedicated near fit and any REAL275 calibration.","",
        "## Artifacts and reproduction","",
        "New input: data/combined-near-expanded/. New raw run: data/evaluation-near-expanded/.",
        "Expansion: data/real275-near-additions/ (table, source cache/exclusions, selection audit, previews and source hashes).",
        "Visual census and frozen-file hash manifest: data/near-expansion-audit/.",
        "Correction output: data/evaluation-near-corrected/{scale_factors.json,split.json,calibration_points.json,results_raw_test.json,results_corrected_test.json,summary.json,comparison.csv,provenance.json}.",
        "All frozen outputs and previous reports are unchanged. Fresh paths are required; existing outputs are rejected.","",
        chr(96)*3+"bash",
        "python near_scale_correction.py --input data/evaluation-near-expanded/results.json --dataset data/combined-near-expanded --output data/evaluation-near-corrected-repeat --report docs/repeat/benchmark-report-near-corrected.md",
        "python -m pytest tests -q",chr(96)*3,""]
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("data/evaluation-near-expanded/results.json"))
    p.add_argument("--dataset",type=Path,default=Path("data/combined-near-expanded"))
    p.add_argument("--output",type=Path,default=Path("data/evaluation-near-corrected"))
    p.add_argument("--report",type=Path,default=Path("docs/benchmark-report-near-corrected.md"))
    p.add_argument("--seed",type=int,default=42);p.add_argument("--near-count",type=int,default=6)
    args=p.parse_args()
    if args.output.exists() or args.report.exists(): raise FileExistsError("Choose fresh output and report paths")
    results=json.loads(args.input.read_text())
    with (args.dataset/"ground_truth.csv").open(newline="") as stream: rows=list(csv.DictReader(stream))
    from scripts.benchmark_report import validate_saved_results
    saved_summary=json.loads(args.input.with_name("summary.json").read_text())
    validate_saved_results(results,rows,saved_summary)
    for r in results:
        if r.get("distance_bucket")!=bucket(r): raise ValueError("Stored bucket disagrees with reference")
    e=run_experiment(results,args.seed,args.near_count)
    metadata={r["scene_id"]:r for r in rows}
    for point in e["scale_factors"]["calibration_samples"]:
        row=metadata[point["scene_id"]]
        point["ground_truth_row"]=row
        point["image_sha256"]=sha256(args.dataset/row["image_path"])
        point["source_results_sha256"]=sha256(args.input)
    provenance=dict(source_results_sha256=sha256(args.input),ground_truth_sha256=sha256(args.dataset/"ground_truth.csv"),
        code_sha256={name:sha256(name) for name in ("scale_correction.py","near_scale_correction.py","evaluate.py","scripts/expand_near_dataset.py","perception/dataset_real275.py")},
        original_runtime=saved_summary["runtime"],inference_during_correction=False)
    e["scale_factors"]["source_results_sha256"]=provenance["source_results_sha256"]
    e["split"]["source_results_sha256"]=provenance["source_results_sha256"]
    text=render_report(e)
    args.output.mkdir(parents=True);args.report.parent.mkdir(parents=True,exist_ok=True)
    for key,name in (("split","split.json"),("scale_factors","scale_factors.json"),
        ("raw_test_results","results_raw_test.json"),("corrected_test_results","results_corrected_test.json"),("summaries","summary.json")):
        write_json(args.output/name,e[key])
    write_json(args.output/"calibration_points.json",e["scale_factors"]["calibration_samples"])
    write_json(args.output/"provenance.json",provenance)
    with (args.output/"comparison.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=["metric","raw","corrected","delta"]);w.writeheader();w.writerows(e["comparison"])
    args.report.write_text(text,encoding="utf-8")
    (args.output/"report.md").write_text(text,encoding="utf-8")
    print(e["near_verdict"])
    print(json.dumps({k:v["by_distance_bucket"] for k,v in e["summaries"].items()},indent=2))


if __name__=="__main__": main()

