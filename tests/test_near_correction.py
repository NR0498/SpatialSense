from copy import deepcopy
import json,random,statistics
from pathlib import Path
import pytest
import near_scale_correction as near
import scale_correction as legacy
from scripts.expand_near_dataset import select_extra


def row(name,truth,predicted,sensor="structure_sensor",status="ok",source="real275"):
    return dict(scene_id=name,true_distance_m=truth,sensor_type=sensor,source_dataset=source,
        object_category="cup",scene_type="hard",distance_reference="gt_translation_z",
        distance_bucket="near" if truth<1 else "far",status=status,
        prediction=dict(front_surface_distance_m=predicted if status=="ok" else None,position_camera_m=[1,2,3]),
        absolute_error_m=abs(predicted-truth) if status=="ok" else None,
        relative_error=abs(predicted-truth)/truth if status=="ok" else None,box_iou=.8)


def fixture():
    rows=[row(f"n{i:02}",.8,1.6,sensor=near.SENSORS[i%5],source="sunrgbd" if i%5<4 else "real275") for i in range(12)]
    for sensor in near.SENSORS:
        rows += [row(f"f-{sensor}-{i}",2,3,sensor=sensor) for i in range(4)]
    rows += [row("near-failure",.7,1,status="no_detection"),row("far-failure",2,3,status="no_detection")]
    return rows


def test_independent_bucket_split_deterministic_isolated_and_preserves_failures():
    rows=fixture()
    cal,test=near.split_results(rows)
    assert {r["scene_id"] for r in cal}.isdisjoint(r["scene_id"] for r in test)
    assert {r["scene_id"] for r in cal+test}=={r["scene_id"] for r in rows}
    assert sum(near.bucket(r)=="near" for r in cal)==6
    assert sum(near.bucket(r)=="far" for r in cal)==10
    assert all(r["status"]=="ok" for r in cal)
    assert {r["scene_id"] for r in test if r["status"]!="ok"}=={"near-failure","far-failure"}
    reverse,_=near.split_results(list(reversed(rows)))
    assert [r["scene_id"] for r in reverse]==[r["scene_id"] for r in cal]
    changed=[r for r in rows if near.bucket(r)=="far"]+[row(f"other{i}",.5,1) for i in range(20)]
    second,_=near.split_results(changed)
    assert {r["scene_id"] for r in second if near.bucket(r)=="far"}=={r["scene_id"] for r in cal if near.bucket(r)=="far"}


def test_far_fit_reuses_legacy_math_and_bucket_only_fallback():
    cal=[row("a",.5,5),row("b",.7,7),
         row("f1",2,4,"kv1"),row("f2",3,3,"kv1"),row("f3",2,8,"kv2")]
    factors=near.fit_scale_factors(cal)
    expected=legacy.fit_scale_factors(cal[2:],sensors=near.SENSORS)
    assert factors["far"]["per_sensor"]==expected["per_sensor"]
    assert factors["far"]["global_fallback_value"]==.5
    assert factors["far"]["per_sensor"]["kv2"]["scale_factor"]==.5
    assert factors["far"]["per_sensor"]["structure_sensor"]["used_global_fallback"] is True
    assert factors["near"]["scale_factor"]==pytest.approx(.1)


def test_pooled_near_median_across_sensors_sources_not_median_of_medians():
    cal=[row("n1",.6,1,"kv1",source="sunrgbd"),row("n2",.7,1,"kv1",source="sunrgbd"),
         row("n3",.8,1,"structure_sensor"),row("f1",2,2,"kv1"),row("f2",2,2,"kv1")]
    f=near.fit_scale_factors(cal)
    assert f["near"]["scale_factor"]==pytest.approx(.7)
    assert f["near"]["calibration_count"]==3
    assert set(f["near"]["calibration_scene_ids"])=={"n1","n2","n3"}


def test_sparse_near_uses_identity_without_borrowing_far_or_test():
    cal=[row("n",.5,3),row("f1",2,10,"kv1"),row("f2",3,10,"kv1")]
    f=near.fit_scale_factors(cal)
    assert f["near"]["scale_factor"]==1
    assert f["near"]["used_fallback"]
    assert f["near"]["global_fallback_value"] is None


def test_exact_one_meter_far_and_test_routing_uses_reference_not_prediction():
    f=near.fit_scale_factors([row("n1",.5,1),row("n2",.6,1.2),row("f1",2,8),row("f2",3,12)])
    test=[row("a",.9,2),row("b",1,.8),row("failure",.6,0,status="no_detection")]
    original=deepcopy(test)
    corrected=near.apply_test_correction(test,f)
    assert near.bucket(test[1])=="far"
    assert corrected[0]["prediction"]["front_surface_distance_m"]==1
    assert corrected[1]["prediction"]["front_surface_distance_m"]==pytest.approx(.2)
    assert corrected[2]==test[2]
    assert test==original
    assert corrected[0]["prediction"]["position_camera_m"]==test[0]["prediction"]["position_camera_m"]
    with pytest.raises(ValueError,match="leakage"):
        near.apply_test_correction([row("n1",.5,1)],f)


def test_test_predictions_cannot_change_fitted_factors():
    rows=fixture()
    cal,test=near.split_results(rows)
    first=near.fit_scale_factors(cal)
    for r in test:
        if r["status"]=="ok": r["prediction"]["front_surface_distance_m"]*=100
    second=near.fit_scale_factors(cal)
    assert first==second


def test_report_has_paired_near_far_and_exact_failure_denominators():
    e=near.run_experiment(fixture())
    text=near.render_report(e)
    assert "Near raw | Near corrected | Far raw | Far corrected" in text
    assert "oracle-bucket" in text
    assert "Small pooled sample" in e["scale_factors"]["near"]["limitation"]
    for b in ("near","far"):
        raw=e["summaries"]["raw_test"]["by_distance_bucket"][b]
        cor=e["summaries"]["corrected_test"]["by_distance_bucket"][b]
        assert raw["targets"]==cor["targets"]
        assert cor["valid_predictions"]==cor["targets"]-1
        assert cor["fraction_within_10_all_targets"]==pytest.approx(cor["valid_predictions"]/cor["targets"])
        assert cor["fraction_within_10_valid_predictions"]==1


def test_far_default_behavior_exactly_matches_previous_saved_experiment():
    original=json.loads(Path("data/evaluation/results.json").read_text())
    e=legacy.run_experiment(original)
    saved=json.loads(Path("data/evaluation-corrected/split.json").read_text())
    assert e["split"]["calibration_scene_ids"]==saved["calibration_scene_ids"]
    assert e["split"]["test_scene_ids"]==saved["test_scene_ids"]


def test_expansion_uses_cache_only_and_respects_existing_and_selected_frame_gaps():
    candidates=[dict(scene_id=f"r{i:03}",source_frame=f"scene_1/{i:04d}_color.png",
                     object_category=("bottle","bowl","cup")[i%3],true_distance_m=.8,scene_type="hard") for i in range(100)]
    existing=[dict(scene_id="old",source_dataset="real275",source_frame="scene_1/0000_color.png")]
    difficulty={r["source_frame"]:dict(scene_type="normal" if r["scene_id"]=="r050" else "hard") for r in candidates}
    selected,exclusions=select_extra(candidates,existing,difficulty,count=6)
    assert selected[0]["scene_id"]=="r050"
    assert selected==select_extra(list(reversed(candidates)),existing,difficulty,count=6)[0]
    numbers=sorted([0]+[int(Path(r["source_frame"]).name[:4]) for r in selected])
    assert all(b-a>=10 for a,b in zip(numbers,numbers[1:]))
    assert all(r in candidates for r in selected)
    assert any(r["reason"]=="gap_under_10_from_existing" for r in exclusions)


def test_near_verdict_does_not_hide_mixed_or_negative_results():
    a=dict(median_absolute_error_m=.5,median_relative_error=.5,percent_within_10=20)
    b=dict(median_absolute_error_m=.2,median_relative_error=.2,percent_within_10=10)
    assert near.verdict(a,b).startswith("Mixed")
    assert near.verdict(a,dict(a)).startswith("Does not help")
    b["percent_within_10"]=40
    assert near.verdict(a,b).startswith("Partially")



def test_near_command_refuses_existing_output_before_reading_inputs(tmp_path,monkeypatch):
    import sys
    out=tmp_path/"frozen";out.mkdir()
    marker=out/"keep";marker.write_bytes(b"unchanged")
    monkeypatch.setattr(sys,"argv",["near_scale_correction.py","--input",str(tmp_path/"missing.json"),
        "--output",str(out),"--report",str(tmp_path/"new.md")])
    with pytest.raises(FileExistsError): near.main()
    assert marker.read_bytes()==b"unchanged"


@pytest.mark.skipif(not Path("data/evaluation-near-corrected/split.json").exists(),reason="Local experiment absent")
def test_saved_near_experiment_is_disjoint_reproducible_and_keeps_every_failure():
    folder=Path("data/evaluation-near-corrected")
    inputs=json.loads(Path("data/evaluation-near-expanded/results.json").read_text())
    saved=json.loads((folder/"split.json").read_text())
    factors=json.loads((folder/"scale_factors.json").read_text())
    corrected=json.loads((folder/"results_corrected_test.json").read_text())
    points=json.loads((folder/"calibration_points.json").read_text())
    experiment=near.run_experiment(inputs)
    assert len(inputs)==68
    assert len(saved["calibration_scene_ids"])==16
    assert len(saved["test_scene_ids"])==52
    assert set(saved["calibration_scene_ids"]).isdisjoint(saved["test_scene_ids"])
    assert set(saved["calibration_scene_ids"])|set(saved["test_scene_ids"])=={r["scene_id"] for r in inputs}
    assert saved["calibration_scene_ids"]==experiment["split"]["calibration_scene_ids"]
    assert saved["test_scene_ids"]==experiment["split"]["test_scene_ids"]
    assert corrected==experiment["corrected_test_results"]
    before={r["scene_id"]:r for r in inputs}
    assert len([r for r in corrected if near.bucket(r)=="near"])==16
    assert [r for r in corrected if r["status"]!="ok"]==[r for r in inputs if r["status"]!="ok"]
    ratios=[p["reference_over_prediction"] for p in points if p["distance_bucket"]=="near"]
    assert len(ratios)==6
    assert factors["near"]["scale_factor"]==statistics.median(ratios)
    for p in points:
        assert p["reference_distance_m"]==before[p["scene_id"]]["true_distance_m"]
        assert float(p["ground_truth_row"]["true_distance_m"])==p["reference_distance_m"]
        assert len(p["image_sha256"])==64
    assert json.loads((folder/"summary.json").read_text())==experiment["summaries"]


@pytest.mark.skipif(not Path("data/combined-near-expanded/ground_truth.csv").exists(),reason="Local expanded dataset absent")
def test_expanded_export_reuses_cache_and_preserves_original_rows():
    from scripts.expand_near_dataset import read_rows,cached
    original=read_rows("data/combined-processed")
    expanded=read_rows("data/combined-near-expanded")
    added=read_rows("data/real275-near-additions")
    assert len(original)==58 and len(expanded)==68 and len(added)==10
    by_id={r["scene_id"]:r for r in expanded}
    for old in original:
        r=by_id[old["scene_id"]]
        for key in old:
            assert r[key]==("original58/"+old[key] if key in ("image_path","depth_path") else old[key])
    eligible={(r["scene_id"],r["object_category"]):r for r in cached()}
    for r in added:
        expected=eligible[(r["scene_id"],r["object_category"])]
        assert float(r["true_distance_m"])==expected["true_distance_m"]<1
        assert r["scene_type"]=="hard"
    audit=json.loads(Path("data/real275-near-additions/selection-audit.json").read_text())
    assert all(r["minimum_gap"]>=10 for r in audit["frame_gaps"])
    survey=json.loads(Path("data/near-expansion-audit/difficulty-survey.json").read_text())
    assert len(survey["frames"])==1255
    assert survey["normal_frames_found"]==0
    assert sum(float(r["true_distance_m"])<1 for r in expanded)==22

