"""export_trt.py on CPU: no TensorRT, no GPU, no weights. Exporter, inspection and
load test are injected doubles.

P0-07: the quantize/nms matrix of §1D (quantize=8 with nms=True rejected before any
work, quantize=8 with nms=False never labelled NMS-free), raw [B,4+nc,N] vs final
[B,K,6] including [B,6,N] with two classes, header/policy cross-checks and manifest.
P1-10: every build in its own directory with a copy of the weights, nothing written
beside the source weights, no artefact overwritten, atomic publication."""
import argparse
import errno
import importlib.util
import json
import threading
from pathlib import Path

import pytest

tool = Path(__file__).resolve().parents[1] / "tools" / "export_trt.py"
spec = importlib.util.spec_from_file_location("export_trt_tool", tool)
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

COCO = {i: ("person" if i == 0 else f"class{i}") for i in range(80)}
JP6 = dict(tensorrt="10.3.0", l4t="# R36 (release), REVISION: 5.2", ultralytics="8.4.210")


# --- matrix ---------------------------------------------------------------------------------


def test_fp16_external_nms_is_the_reference():
    p = ex.resolve_policy(16, None)
    assert (p["expected_layout"], p["expected_end2end"], p["nms_external"], p["nms_free"]) == ("raw", False, True, False)
    assert p["warnings"] == []


def test_fp16_nms_free_is_a_separate_experiment():
    p = ex.resolve_policy(16, False)
    assert (p["expected_layout"], p["expected_end2end"], p["nms_free"]) == ("final", True, True)
    assert "separate experiment" in p["warnings"][0]


def test_int8_external_nms_requires_calibration_data():
    with pytest.raises(ex.PolicyError, match="calibration"):
        ex.resolve_policy(8, None)
    p = ex.resolve_policy(8, None, data="calib.yaml")
    assert p["expected_layout"] == "raw" and p["nms_external"]


def test_int8_nms_false_is_never_classified_nms_free_on_jetpack6():
    p = ex.resolve_policy(8, False, data="calib.yaml", jetpack6_trt103=True)
    assert (p["expected_layout"], p["expected_end2end"], p["nms_free"], p["nms_external"]) == ("raw", False, False, True)
    assert "NOT classified as NMS-free" in p["warnings"][0]
    other = ex.resolve_policy(8, False, data="calib.yaml", jetpack6_trt103=False)
    assert other["expected_layout"] == "final"


@pytest.mark.parametrize("jp6", [True, False])
def test_int8_embedded_nms_is_rejected_before_any_work(tmp_path, monkeypatch, jp6):
    with pytest.raises(ex.PolicyError, match="nms=True"):
        ex.resolve_policy(8, True, data="calib.yaml", jetpack6_trt103=jp6)
    weights = tmp_path / "models" / "w.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"weights")
    called = []
    monkeypatch.setattr(ex, "make_job", lambda *a, **k: called.append("job"))
    monkeypatch.setattr(ex, "check_space", lambda *a, **k: called.append("space"))
    a = ex.cli(["--weights", str(weights), "--quantize", "8", "--nms", "true", "--data", str(tmp_path / "c.yaml"),
                "--output-dir", str(tmp_path / "out"), "--work-dir", str(tmp_path / "work")])
    with pytest.raises(ex.PolicyError):
        ex.run(a, export_fn=lambda *a, **k: called.append("export"), info=JP6)
    assert called == [] and not (tmp_path / "work").exists() and not (tmp_path / "out").exists()
    monkeypatch.setattr(ex, "platform_info", lambda: dict(JP6))   # never import TensorRT in CPU tests
    assert ex.main(["--weights", str(weights), "--quantize", "8", "--nms", "true", "--data", "c.yaml",
                    "--output-dir", str(tmp_path / "out"), "--work-dir", str(tmp_path / "work")]) == 2


def test_embedded_nms_fp16_is_outside_the_matrix():
    p = ex.resolve_policy(16, True)
    assert p["expected_layout"] == "final" and not p["nms_free"] and "outside" in p["warnings"][0]
    for bad in [(32, None), (16, "maybe")]:
        with pytest.raises(ex.PolicyError):
            ex.resolve_policy(*bad)


def test_cli_nms_values_and_defaults():
    a = ex.cli(["--weights", "w.pt"])
    assert (a.imgsz, a.batch, a.quantize, a.nms, a.nms_given, a.workspace, a.simplify) == (640, 1, 16, None, False, 4.0, True)
    assert a.output_dir == ex.DEFAULT_OUTPUT and not a.output_dir.is_relative_to(ex.REPO)
    assert ex.cli(["--weights", "w.pt", "--nms", "false"]).nms is False
    assert ex.cli(["--weights", "w.pt", "--nms", "True"]).nms is True
    with pytest.raises(SystemExit):
        ex.cli(["--weights", "w.pt", "--nms", "maybe"])
    with pytest.raises(SystemExit):
        ex.cli(["--weights", "w.pt", "--imgsz", "1000"])
    with pytest.raises(argparse.ArgumentTypeError):
        ex.parse_nms("x")


# --- inspection (P0-07) ----------------------------------------------------------------------


def inspection(out_shape, *, names=COCO, end2end=False, nms=None, quantize=16, in_shape=(1, 3, 640, 640),
               dynamic=False, profile=None, outputs=1, task="detect"):
    inp = dict(name="images", dtype="FLOAT", shape=list(in_shape), dynamic=dynamic, format="linear")
    if dynamic:
        inp["profile"] = profile
    out = [dict(name=f"output{i}", dtype="FLOAT", shape=list(out_shape), dynamic=-1 in out_shape, format="linear")
           for i in range(outputs)]
    header = dict(task=task, names={str(k): v for k, v in names.items()}, end2end=end2end, batch=in_shape[0],
                  imgsz=list(in_shape[2:]), args=dict(quantize=quantize, nms=nms, dynamic=dynamic, batch=in_shape[0]))
    return dict(header=header, io=dict(inputs=[inp], outputs=out, profiles=1, layers=10), tensorrt="10.3.0")


def test_raw_reference_engine_validates():
    v = ex.validate_inspection(inspection((1, 84, 8400)), policy=ex.resolve_policy(16, None), imgsz=640, batch=1)
    assert v["layout"] == "raw" and v["output"]["nms_external"] and not v["effective_end2end"]
    assert v["profile"] == dict(kind="static", shape=[1, 3, 640, 640]) and v["nc"] == 80


def test_two_class_raw_output_is_not_mistaken_for_final():
    insp = inspection((1, 6, 8400), names={0: "person", 1: "car"})
    v = ex.validate_inspection(insp, policy=ex.resolve_policy(16, None), imgsz=640)
    assert v["layout"] == "raw" and v["nc"] == 2
    insp["header"]["end2end"] = True                      # header claims a final output
    with pytest.raises(ValueError, match="metadata declares"):
        ex.validate_inspection(insp)


def test_nms_free_engine_validates_as_final():
    insp = inspection((1, 300, 6), end2end=True, nms=False)
    v = ex.validate_inspection(insp, policy=ex.resolve_policy(16, False), imgsz=640)
    assert v["layout"] == "final" and v["effective_end2end"] and not v["output"]["nms_external"]


def test_nms_free_request_on_a_raw_head_is_reported_not_nms_free():
    insp = inspection((1, 84, 8400), end2end=False, nms=False)
    v = ex.validate_inspection(insp, policy=ex.resolve_policy(16, False), imgsz=640)
    assert v["layout"] == "raw" and v["policy"]["nms_free"] is False
    assert any("not NMS-free" in w for w in v["policy"]["warnings"])


def test_int8_nms_false_engine_must_be_raw():
    policy = ex.resolve_policy(8, False, data="c.yaml")
    ok = ex.validate_inspection(inspection((1, 84, 8400), quantize=8, nms=False), policy=policy, imgsz=640)
    assert ok["layout"] == "raw" and not ok["policy"]["nms_free"]
    with pytest.raises(ValueError):
        ex.validate_inspection(inspection((1, 300, 6), quantize=8, nms=False, end2end=True), policy=policy)


@pytest.mark.parametrize("kw,match", [
    (dict(names={0: "car", 1: "person"}), "person"),
    (dict(task="segment"), "task"),
    (dict(outputs=2), "1 output"),
])
def test_inspection_rejects_unusable_engines(kw, match):
    with pytest.raises(ValueError, match=match):
        ex.validate_inspection(inspection((1, 84, 8400), **kw))


def test_inspection_rejects_requests_the_engine_does_not_match():
    insp = inspection((1, 84, 8400))
    with pytest.raises(ValueError, match="imgsz"):
        ex.validate_inspection(insp, imgsz=960)
    with pytest.raises(ValueError, match="batch"):
        ex.validate_inspection(insp, batch=4)
    with pytest.raises(ValueError, match="quantize"):
        ex.validate_inspection(insp, policy=ex.resolve_policy(8, None, data="c.yaml"))
    with pytest.raises(ValueError, match="dynamic"):
        ex.validate_inspection(insp, dynamic=True)
    with pytest.raises(ValueError, match="neither"):
        ex.validate_inspection(inspection((1, 84, 9000)))     # anchors of another size


def test_dynamic_profile_is_recorded():
    prof = [[1, 3, 32, 32], [2, 3, 640, 640], [4, 3, 1280, 1280]]
    insp = inspection((-1, 84, -1), in_shape=(-1, 3, -1, -1), dynamic=True, profile=prof)
    v = ex.validate_inspection(insp, policy=ex.resolve_policy(16, None), batch=4, dynamic=True)
    assert v["profile"] == dict(kind="dynamic", min=prof[0], opt=prof[1], max=prof[2]) and v["layout"] == "raw"


def test_dynamic_batch_only_profile_locks_spatial_dims():
    import inference
    prof = [[1, 3, 1280, 1280], [4, 3, 1280, 1280], [4, 3, 1280, 1280]]
    insp = inspection((-1, 5, 33600), names={0: "person"}, in_shape=(-1, 3, 1280, 1280), dynamic=True, profile=prof)
    v = ex.validate_inspection(insp, policy=ex.resolve_policy(16, None), batch=4, dynamic=True)
    assert v["profile"] == dict(kind="dynamic", min=prof[0], opt=prof[1], max=prof[2]) and v["layout"] == "raw"
    p = inference.Profile.dynamic(1, 4, 4, (1280, 1280), (1280, 1280))
    assert p.static_hw == (1280, 1280) and p.admits((1280, 1280)) and not p.admits((736, 1280))
    assert p.chunks(1) == [(0, 1, 0)] and p.chunks(3) == [(0, 3, 0)] and p.chunks(5) == [(0, 4, 0), (4, 1, 0)]


# --- isolated builds and publication (P1-10) ------------------------------------------------


def fake_export(content):
    """Writes <stem>.onnx and <stem>.engine beside the weights it is given, as Ultralytics."""
    def export(weights, **kwargs):
        weights = Path(weights)
        weights.with_suffix(".onnx").write_bytes(b"onnx")
        engine = weights.with_suffix(".engine")
        engine.write_bytes(content + json.dumps(kwargs, sort_keys=True).encode())
        return engine.name
    return export


def source_weights(tmp_path):
    models = tmp_path / "src" / "models"
    models.mkdir(parents=True)
    w = models / "yolo26m.pt"
    w.write_bytes(b"pt-weights")
    return w


def test_builds_are_isolated_and_never_touch_the_source(tmp_path):
    w = source_weights(tmp_path)
    jobs = []
    for content, size in ((b"A", 960), (b"B", 1280)):
        job, copy = ex.make_job(tmp_path / "work", w, f"t{size}")
        result = ex.build(copy, job, dict(imgsz=size, workspace=4), export_fn=fake_export(content))
        jobs.append((job, result["engine"]))
    assert sorted(p.name for p in w.parent.iterdir()) == ["yolo26m.pt"]       # nothing beside the original
    (job_a, eng_a), (job_b, eng_b) = jobs
    assert job_a != job_b and eng_a.parent == job_a and eng_b.parent == job_b
    assert eng_a.read_bytes().startswith(b"A") and eng_b.read_bytes().startswith(b"B")
    assert b'"workspace": 4' in eng_a.read_bytes()                             # workspace really passed


def test_exporter_writing_outside_its_job_is_refused(tmp_path):
    w = source_weights(tmp_path)
    job, copy = ex.make_job(tmp_path / "work", w, "t")
    stray = tmp_path / "elsewhere.engine"
    with pytest.raises(RuntimeError, match="outside its job"):
        ex.build(copy, job, {}, export_fn=lambda *a, **k: (stray.write_bytes(b"x"), stray)[1])


def test_paths_inside_the_repository_are_refused(tmp_path):
    with pytest.raises(ex.PolicyError, match="inside the Git repository"):
        ex.outside_repo(ex.EDGE / "engines", "--output-dir")
    with pytest.raises(ex.PolicyError):
        ex.make_job(ex.EDGE / "src" / "models", Path(__file__), "t")


def args_for(tmp_path, w, *extra):
    return ex.cli(["--weights", str(w), "--imgsz", "640", "--output-dir", str(tmp_path / "published"),
                   "--work-dir", str(tmp_path / "work"), *extra])


def run_build(tmp_path, monkeypatch, content=b"E", *extra, insp=None):
    w = source_weights(tmp_path)
    monkeypatch.setattr(ex, "check_space", lambda *a, **k: {"/": 99.0})
    smoke = dict(layout="raw", gpu_executions=1, persons=[0])
    return ex.run(args_for(tmp_path, w, *extra), export_fn=fake_export(content),
                  inspect_fn=lambda e: insp or inspection((1, 84, 8400)), smoke_fn=lambda *a: smoke, info=JP6), w


def test_full_build_publishes_engine_and_manifest_atomically(tmp_path, monkeypatch):
    result, w = run_build(tmp_path, monkeypatch)
    dest = Path(result["published"])
    assert sorted(p.name for p in dest.iterdir()) == ["model.engine", "model.engine.json"]
    m = json.loads((dest / "model.engine.json").read_text())
    assert m["weights"]["sha256"] == ex.sha256_file(w) and m["engine"]["sha256"] == ex.sha256_file(dest / "model.engine")
    assert m["policy"] == dict(quantize=16, nms=None, nms_external=True, nms_free=False, warnings=[])
    assert m["effective_end2end"] is False and m["output"]["layout"] == "raw" and m["profile"]["kind"] == "static"
    assert m["export_args"]["workspace"] == 4.0 and m["platform"]["tensorrt"] == "10.3.0"
    assert m["validation"]["passed"] and m["origin"] == "built" and m["calibration"] is None
    assert dest.name == f"yolo26m_fp16_640_b1_nmsext_{m['weights']['sha256'][:12]}"
    assert not list(dest.parent.glob(".staging-*"))
    assert sorted(p.name for p in w.parent.iterdir()) == ["yolo26m.pt"]


def test_republishing_never_overwrites_a_different_engine(tmp_path, monkeypatch):
    first, _ = run_build(tmp_path, monkeypatch, b"E")
    again, _ = run_build(tmp_path / "x", monkeypatch, b"E")  # same name, other tree: independent
    assert Path(first["published"]).exists() and Path(again["published"]).exists()
    m = first["manifest"]
    engine = Path(first["published"]) / "model.engine"
    assert ex.publish(engine, m, Path(first["published"]).parent) == Path(first["published"])   # identical: no-op
    other = tmp_path / "other.engine"
    other.write_bytes(b"different")
    changed = dict(m, engine=dict(m["engine"], sha256=ex.sha256_file(other)))
    with pytest.raises(FileExistsError):
        ex.publish(other, changed, Path(first["published"]).parent)
    assert ex.sha256_file(engine) == m["engine"]["sha256"]                                     # untouched
    dest = ex.publish(other, changed, Path(first["published"]).parent, force=True)
    assert ex.sha256_file(dest / "model.engine") == changed["engine"]["sha256"]
    assert list(dest.parent.glob(".retired-*"))                                                 # previous kept aside


def test_failed_validation_publishes_nothing(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        run_build(tmp_path, monkeypatch, b"E", insp=inspection((1, 300, 6), end2end=True))
    assert not (tmp_path / "published").exists() or not any((tmp_path / "published").iterdir())


def test_published_manifest_is_accepted_by_the_edge_engine(tmp_path, monkeypatch):
    import inference
    result, _ = run_build(tmp_path, monkeypatch)
    engine = Path(result["published"]) / "model.engine"
    assert inference.verify_manifest(engine)["name"] == result["manifest"]["name"]
    with open(engine, "r+b") as f:
        f.write(b"X")                                                                           # corruption
    with pytest.raises(inference.IncompatibleModel, match="corrupt"):
        inference.verify_manifest(engine)


def test_dry_run_reports_the_plan(tmp_path):
    w = source_weights(tmp_path)
    r = ex.run(args_for(tmp_path, w, "--dry-run", "--nms", "false"), info=JP6)
    assert r["mode"] == "dry-run" and r["export_args"]["nms"] is False and r["export_args"]["workspace"] == 4.0
    assert r["policy"]["expected_layout"] == "final" and "nmsfree" in r["name"]
    assert not (tmp_path / "work").exists()


# --- adopt / verify ----------------------------------------------------------------------------


def adopt_setup(tmp_path, monkeypatch, weights_sha=None):
    w = source_weights(tmp_path)
    src = tmp_path / "probe"
    src.mkdir()
    engine = src / "yolo26m.engine"
    engine.write_bytes(b"compiled")
    (src / "SHA256SUMS").write_text(f"{weights_sha or ex.sha256_file(w)}  yolo26m.pt\n"
                                    f"{ex.sha256_file(engine)}  yolo26m.engine\n")
    (src / "build_True.json").write_text(json.dumps(dict(args=dict(workspace=4), file="yolo26m.engine", elapsed_s=1.0)))
    monkeypatch.setattr(ex, "check_space", lambda *a, **k: {"/": 99.0})
    return w, engine


def adopt(tmp_path, w, engine, *extra):
    a = ex.cli(["--weights", str(w), "--adopt-engine", str(engine), "--output-dir", str(tmp_path / "published"),
                *extra])
    return ex.run(a, inspect_fn=lambda e: inspection((1, 84, 33600), in_shape=(1, 3, 1280, 1280)),
                  smoke_fn=lambda *a: dict(layout="raw"), info=JP6)


def test_adopt_publishes_an_existing_engine_with_its_build_record(tmp_path, monkeypatch):
    w, engine = adopt_setup(tmp_path, monkeypatch)
    r = adopt(tmp_path, w, engine)
    m = r["manifest"]
    assert m["origin"] == "adopted" and m["build"]["elapsed_s"] == 1.0 and m["input"]["shape"] == [1, 3, 1280, 1280]
    assert Path(r["published"]).name.startswith("yolo26m_fp16_1280_b1_nmsext_")
    assert engine.read_bytes() == b"compiled"                                                   # source untouched


def test_adopt_refuses_contradictions(tmp_path, monkeypatch):
    w, engine = adopt_setup(tmp_path, monkeypatch)
    with pytest.raises(ex.PolicyError, match="nms"):
        adopt(tmp_path, w, engine, "--nms", "false")
    with pytest.raises(ex.PolicyError, match="quantize"):
        adopt(tmp_path, w, engine, "--quantize", "8")
    w2, engine2 = adopt_setup(tmp_path / "b", monkeypatch, weights_sha="0" * 64)
    with pytest.raises(ValueError, match="checkpoint"):
        adopt(tmp_path / "b", w2, engine2)


def test_calibration_hash_and_separation(tmp_path):
    images = tmp_path / "calib" / "images"
    images.mkdir(parents=True)
    for i in range(3):
        (images / f"{i}.jpg").write_bytes(b"x" * (i + 1))
    yaml_file = tmp_path / "calib" / "calib.yaml"
    yaml_file.write_text("path: .\ntrain: images\nnames: {0: person}\n")
    h = ex.calibration_hash(yaml_file, forbidden=[tmp_path / "eval"])
    assert h["files"] == 3 and len(h["sha256"]) == 64
    (images / "3.jpg").write_bytes(b"new")
    assert ex.calibration_hash(yaml_file, forbidden=[tmp_path / "eval"])["sha256"] != h["sha256"]
    with pytest.raises(ex.PolicyError, match="validation area"):
        ex.calibration_hash(yaml_file, forbidden=[tmp_path / "calib"])
    evalset = tmp_path / "eval" / "visdrone_val"
    evalset.mkdir(parents=True)
    leak = tmp_path / "calib" / "leak.yaml"
    leak.write_text(f"path: {evalset}\ntrain: .\n")
    with pytest.raises(ex.PolicyError, match="validation area"):
        ex.calibration_hash(leak, forbidden=[tmp_path / "eval"])
    same = tmp_path / "calib" / "same.yaml"
    same.write_text("path: .\ntrain: images\nval: images\n")
    with pytest.raises(ex.PolicyError, match="same images"):
        ex.calibration_hash(same, forbidden=[tmp_path / "eval"])


def test_p1_17_calibration_txt_list_and_val_disjointness(tmp_path):
    ds = tmp_path / "aerial" / "1class"
    imgs = ds / "images"
    imgs.mkdir(parents=True)
    for name in ("c0.jpg", "c1.jpg", "v0.jpg"):
        (imgs / name).write_bytes(b"img-" + name.encode())
    (ds / "calibration.txt").write_text("images/c0.jpg\nimages/c1.jpg\n")
    (ds / "val.txt").write_text("images/v0.jpg\n")
    cal_yaml = tmp_path / "aerial" / "calibration_1class.yaml"
    cal_yaml.write_text(f"path: {ds}\nnames:\n- person\ntrain: calibration.txt\nval: calibration.txt\n")
    info = ex.calibration_hash(cal_yaml, forbidden=[tmp_path / "eval"])
    assert info["files"] == 2 and info["split"] == "val" and len(info["paths_sha256"]) == 64
    assert info["disjoint_checked"] == [dict(path=str((ds / "val.txt").resolve()), validation_images=1, overlap=0)]
    # Passing a dataset YAML whose val split is val.txt is refused
    val_yaml = tmp_path / "aerial" / "dataset.yaml"
    val_yaml.write_text(f"path: {ds}\ntrain: calibration.txt\nval: val.txt\n")
    with pytest.raises(ex.PolicyError, match="validation data"):
        ex.calibration_hash(val_yaml, forbidden=[tmp_path / "eval"])
    # Overlap between calibration.txt and val.txt is refused
    (ds / "calibration.txt").write_text("images/c0.jpg\nimages/v0.jpg\n")
    with pytest.raises(ex.PolicyError, match="overlaps 1 validation"):
        ex.calibration_hash(cal_yaml, forbidden=[tmp_path / "eval"])


def test_p1_17_audited_dataloader_records_consumed_paths(tmp_path):
    p0, p1 = (tmp_path / "a.jpg").resolve(), (tmp_path / "b.jpg").resolve()
    audit = {}
    loader = ex._AuditedDataLoader([{"im_file": [str(p0)]}, {"im_file": [str(p1)]}], audit)
    it = iter(loader)
    assert next(it)["im_file"] == [str(p0)]
    it.close()  # partial iteration still records consumed paths
    assert audit["batches_consumed"] == 1 and audit["unique_images_consumed"] == 1
    assert audit["sample_consumed"] == [str(p0)]


# --- P1 #18 (audit): idempotence checks the real bytes; --force never leaves the target missing ---


def test_p1_18_idempotent_publish_recomputes_the_engine_hash(tmp_path, monkeypatch):
    first, _ = run_build(tmp_path, monkeypatch, b"E")
    dest, m = Path(first["published"]), first["manifest"]
    good = tmp_path / "good.engine"
    good.write_bytes((dest / "model.engine").read_bytes())
    (dest / "model.engine").write_bytes(b"tampered")           # the manifest still claims the old hash
    with pytest.raises(FileExistsError, match="altered"):
        ex.publish(good, m, dest.parent)                        # never reported as "already published"
    (dest / "model.engine").unlink()                            # incomplete artefact: same answer
    with pytest.raises(FileExistsError):
        ex.publish(good, m, dest.parent)
    assert ex.publish(good, m, dest.parent, force=True) == dest  # repaired explicitly
    assert ex.sha256_file(dest / "model.engine") == m["engine"]["sha256"]
    assert ex.publish(good, m, dest.parent) == dest             # now truly identical: no-op


def test_p1_18_forced_replacement_is_one_atomic_switch(tmp_path, monkeypatch):
    first, _ = run_build(tmp_path, monkeypatch, b"E")
    dest, m = Path(first["published"]), first["manifest"]
    original = (dest / "model.engine").read_bytes()
    other = tmp_path / "other.engine"
    other.write_bytes(b"different")
    changed = dict(m, engine=dict(m["engine"], sha256=ex.sha256_file(other)))

    def complete(manifest):
        on_disk = json.loads((dest / "model.engine.json").read_text())
        return (on_disk["engine"]["sha256"] == manifest["engine"]["sha256"]
                == ex.sha256_file(dest / "model.engine"))

    class Death(BaseException):
        pass

    # 1) the process dies at the switch: the previous artefact is still complete in place
    def dies(a, b):
        raise Death()

    with pytest.raises(Death):
        ex.publish(other, changed, dest.parent, force=True, swap=dies)
    assert complete(m) and not list(dest.parent.glob(".staging-*"))

    # 2) it dies right after the switch, before the old one is put aside: the new one is live
    seen = []

    def watched(a, b):
        seen.append((a.exists(), b.exists()))
        ex.exchange(a, b)
        seen.append((a.exists(), b.exists()))

    real_rename = ex.os.rename

    def rename(src, dst, *a, **kw):
        if Path(dst).name.startswith(".retired-"):
            raise Death()
        return real_rename(src, dst, *a, **kw)

    monkeypatch.setattr(ex.os, "rename", rename)
    with pytest.raises(Death):
        ex.publish(other, changed, dest.parent, force=True, swap=watched)
    monkeypatch.setattr(ex.os, "rename", real_rename)
    assert complete(changed) and seen == [(True, True), (True, True)]  # both names exist throughout

    # 3) the normal path: replaced in one exchange, previous artefact kept aside
    back = tmp_path / "back.engine"
    back.write_bytes(original)
    assert ex.publish(back, m, dest.parent, force=True) == dest
    assert complete(m) and list(dest.parent.glob(".retired-*"))


# --- P1 #18 (re-verification): no rollback copy lost after the exchange; serialised publication ---


def holds(dest, manifest):
    """``dest`` is a complete artefact of exactly ``manifest``'s engine."""
    on_disk = json.loads((dest / "model.engine.json").read_text())
    return on_disk["engine"]["sha256"] == manifest["engine"]["sha256"] == ex.sha256_file(dest / "model.engine")


def replacement(tmp_path, manifest, content=b"different"):
    other = tmp_path / f"other-{content.decode()}.engine"
    other.write_bytes(content)
    return other, dict(manifest, engine=dict(manifest["engine"], sha256=ex.sha256_file(other)))


def test_p1_18_failed_fsync_after_the_exchange_is_undone_and_keeps_the_previous_engine(tmp_path, monkeypatch):
    first, _ = run_build(tmp_path, monkeypatch, b"E")
    dest, m = Path(first["published"]), first["manifest"]
    other, changed = replacement(tmp_path, m)
    swaps, real_fsync = [], ex._fsync_dir

    def swap(a, b):
        swaps.append((a.name, b.name))
        ex.exchange(a, b)

    def fsync_dir(path):
        if Path(path) == dest.parent and swaps:              # the directory fsync after the exchange
            raise OSError(errno.EIO, "Input/output error")
        return real_fsync(path)

    monkeypatch.setattr(ex, "_fsync_dir", fsync_dir)
    with pytest.raises(OSError, match="Input/output"):
        ex.publish(other, changed, dest.parent, force=True, swap=swap)
    assert len(swaps) == 2 and swaps[0] == swaps[1]             # exchanged, then exchanged back atomically
    assert holds(dest, m)                                        # the previous engine is live and intact
    assert not list(dest.parent.glob(".staging-*")) and not list(dest.parent.glob(".retired-*"))
    assert other.read_bytes() == b"different"                    # only the staged copy was dropped
    monkeypatch.setattr(ex, "_fsync_dir", real_fsync)
    assert ex.publish(other, changed, dest.parent, force=True) == dest and holds(dest, changed)
    (retired,) = dest.parent.glob(".retired-*")                  # and now the previous one is kept aside
    assert holds(retired, m)


def test_p1_18_failed_fsync_and_failed_undo_still_keep_the_previous_engine(tmp_path, monkeypatch):
    first, _ = run_build(tmp_path, monkeypatch, b"E")
    dest, m = Path(first["published"]), first["manifest"]
    other, changed = replacement(tmp_path, m)
    swaps, real_fsync = [], ex._fsync_dir

    def swap_once(a, b):
        swaps.append(1)
        if len(swaps) > 1:
            raise OSError(errno.EIO, "exchange failed")
        ex.exchange(a, b)

    def fsync_dir(path):
        if Path(path) == dest.parent and swaps:
            raise OSError(errno.EIO, "Input/output error")
        return real_fsync(path)

    monkeypatch.setattr(ex, "_fsync_dir", fsync_dir)
    with pytest.raises(OSError, match="Input/output"):
        ex.publish(other, changed, dest.parent, force=True, swap=swap_once)
    assert len(swaps) == 2 and holds(dest, changed)              # the undo failed: the new one is live...
    (kept,) = list(dest.parent.glob(".retired-*")) + list(dest.parent.glob(".staging-*"))
    assert holds(kept, m)                                        # ...and the previous one is never deleted


def test_p1_18_concurrent_publications_without_force_never_replace_each_other(tmp_path, monkeypatch):
    first, _ = run_build(tmp_path, monkeypatch, b"E")
    m = first["manifest"]
    out = tmp_path / "race"
    a, ma = replacement(tmp_path, m, b"A")
    b, mb = replacement(tmp_path, m, b"B")
    inside, go = threading.Event(), threading.Event()
    copies, real_copy = [], ex.shutil.copy2

    def copy2(src, dst, *args, **kw):                            # staging of each publication
        copies.append(threading.current_thread().name)
        if threading.current_thread().name == "first":
            inside.set()
            assert go.wait(5)                                    # holds the publication open
        return real_copy(src, dst, *args, **kw)

    monkeypatch.setattr(ex.shutil, "copy2", copy2)
    results = {}

    def publish(name, engine, manifest):
        try:
            results[name] = ex.publish(engine, manifest, out)
        except Exception as e:
            results[name] = e

    t1 = threading.Thread(target=publish, args=("first", a, ma), name="first")
    t2 = threading.Thread(target=publish, args=("second", b, mb), name="second")
    t1.start()
    try:
        assert inside.wait(5)                                    # the first one is between check and rename
        t2.start()
        t2.join(0.3)
        assert copies == ["first"] and t2.is_alive()             # the second waits: it cannot even stage
    finally:
        go.set()
        t1.join(5)
        if t2.ident is not None:
            t2.join(5)
    dest = out / m["name"]
    assert results["first"] == dest and isinstance(results["second"], FileExistsError)
    assert holds(dest, ma) and copies == ["first"]               # never replaced by the second one
    assert not list(out.glob(".staging-*")) and not list(out.glob(".retired-*"))


def test_p1_18_concurrent_identical_publications_publish_once_and_reuse(tmp_path, monkeypatch):
    first, _ = run_build(tmp_path, monkeypatch, b"E")
    m = first["manifest"]
    out = tmp_path / "race"
    a, ma = replacement(tmp_path, m, b"A")
    copies, real_copy = [], ex.shutil.copy2
    monkeypatch.setattr(ex.shutil, "copy2", lambda *x, **kw: (copies.append(1), real_copy(*x, **kw))[1])
    barrier = threading.Barrier(4)
    results = []

    def publish():
        barrier.wait(5)                                          # all start at the same instant
        results.append(ex.publish(a, ma, out))

    threads = [threading.Thread(target=publish) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    dest = out / m["name"]
    assert results == [dest] * 4 and len(copies) == 1 and holds(dest, ma)   # one publication, three reuses
    assert not list(out.glob(".staging-*"))


def test_p1_a08_calibration_rejects_copies_hardlinks_symlinks_sequences_and_bad_audit(tmp_path):
    """P1-A08: Detect byte-identical copies, hardlinks, symlinked val.txt, VisDrone sequence
    overlap and incomplete/foreign calibration audits (while supporting drop_last)."""
    import os

    # 1) Byte-identical copy of a validation image -> rejected
    d1 = tmp_path / "copy_case"
    (d1 / "images" / "val").mkdir(parents=True)
    (d1 / "images" / "calibration").mkdir(parents=True)
    (d1 / "images" / "val" / "a.jpg").write_bytes(b"identical-image-payload-123")
    (d1 / "images" / "calibration" / "renamed.jpg").write_bytes(b"identical-image-payload-123")
    (d1 / "calibration.yaml").write_text(f"path: {d1}\ntrain: images/calibration\nval: images/calibration\n")
    with pytest.raises(ex.PolicyError, match="byte-identical"):
        ex.calibration_hash(d1 / "calibration.yaml", forbidden=())

    # 2) Hardlink of a validation image -> rejected
    d2 = tmp_path / "hardlink_case"
    (d2 / "images" / "val").mkdir(parents=True)
    (d2 / "images" / "calibration").mkdir(parents=True)
    v2 = d2 / "images" / "val" / "v.jpg"
    v2.write_bytes(b"hardlink-payload")
    os.link(v2, d2 / "images" / "calibration" / "c.jpg")
    (d2 / "calibration.yaml").write_text(f"path: {d2}\ntrain: images/calibration\nval: images/calibration\n")
    with pytest.raises(ex.PolicyError, match="hardlink"):
        ex.calibration_hash(d2 / "calibration.yaml", forbidden=())

    # 3) Symlink val.txt -> calibration.txt -> rejected
    d3 = tmp_path / "symlink_case"
    (d3 / "images" / "calibration").mkdir(parents=True)
    c3 = d3 / "images" / "calibration" / "c.jpg"
    c3.write_bytes(b"unique-bytes")
    cal_txt = d3 / "calibration.txt"
    cal_txt.write_text(f"{c3}\n")
    (d3 / "val.txt").symlink_to(cal_txt)
    (d3 / "calibration.yaml").write_text(f"path: {d3}\ntrain: calibration.txt\nval: calibration.txt\n")
    with pytest.raises(ex.PolicyError, match="matches validation/test"):
        ex.calibration_hash(d3 / "calibration.yaml", forbidden=())

    # 4) VisDrone sequence overlap -> rejected
    d4 = tmp_path / "seq_case"
    (d4 / "images" / "val").mkdir(parents=True)
    (d4 / "images" / "calibration").mkdir(parents=True)
    (d4 / "images" / "val" / "0000001_00001_d_0000001.jpg").write_bytes(b"frame-1")
    (d4 / "images" / "calibration" / "0000001_00002_d_0000002.jpg").write_bytes(b"frame-2")
    (d4 / "calibration.yaml").write_text(f"path: {d4}\ntrain: images/calibration\nval: images/calibration\n")
    with pytest.raises(ex.PolicyError, match="sequence"):
        ex.calibration_hash(d4 / "calibration.yaml", forbidden=())

    # 5) validate_calibration_audit: accepts drop_last when batch_size=4, rejects foreign or 0 consumed
    d5 = tmp_path / "ok_case"
    (d5 / "images" / "calibration").mkdir(parents=True)
    imgs = []
    for i in range(5):
        p = d5 / "images" / "calibration" / f"img_{i}.jpg"
        p.write_bytes(f"unique-{i}".encode())
        imgs.append(str(p.resolve()))
    (d5 / "calibration.yaml").write_text(f"path: {d5}\ntrain: images/calibration\nval: images/calibration\n")
    cal = ex.calibration_hash(d5 / "calibration.yaml", forbidden=())
    # batch_size=4 with 5 images -> drop_last consumes 4 images (valid!)
    ex.validate_calibration_audit(cal, {
        "dataset_paths_sha256": cal["paths_sha256"],
        "batch_size": 4,
        "fraction": 1.0,
        "unique_images_consumed": 4,
        "consumed_paths": imgs[:4],
    }, batch_size=4)
    # Foreign image consumed -> rejected
    with pytest.raises(RuntimeError, match="unexpected image"):
        ex.validate_calibration_audit(cal, {
            "dataset_paths_sha256": cal["paths_sha256"],
            "batch_size": 1,
            "fraction": 1.0,
            "unique_images_consumed": 5,
            "consumed_paths": imgs[:4] + ["/tmp/foreign.jpg"],
        }, batch_size=1)
    # 0 images consumed -> rejected
    with pytest.raises(RuntimeError, match="missing consumed_paths"):
        ex.validate_calibration_audit(cal, {
            "dataset_paths_sha256": cal["paths_sha256"],
            "unique_images_consumed": 0,
        })


def test_p2_a04_concurrent_failing_exports_restore_global_symbols(tmp_path, monkeypatch):
    """P2-A04: Concurrent ultralytics_export() calls failing with exceptions must not leave
    Exporter.get_int8_calibration_dataloader or torch2onnx monkey-patched."""
    import sys
    import types

    class FakeExporter:
        @staticmethod
        def get_int8_calibration_dataloader(self, prefix=""):
            return "ORIG_LOADER"

    def orig_t2o(*a, **k):
        return "ORIG_T2O"

    class FakeYOLO:
        def __init__(self, path):
            self.path = path
        def export(self, **kw):
            import time
            time.sleep(0.05)
            raise RuntimeError("boom export")

    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = FakeYOLO
    fake_eng = types.ModuleType("ultralytics.engine")
    fake_exporter_mod = types.ModuleType("ultralytics.engine.exporter")
    fake_exporter_mod.Exporter = FakeExporter
    fake_utils = types.ModuleType("ultralytics.utils")
    fake_utils_exp = types.ModuleType("ultralytics.utils.export")
    fake_export_eng = types.ModuleType("ultralytics.utils.export.engine")
    fake_export_eng.torch2onnx = orig_t2o

    for name, mod in [
        ("ultralytics", fake_ultra),
        ("ultralytics.engine", fake_eng),
        ("ultralytics.engine.exporter", fake_exporter_mod),
        ("ultralytics.utils", fake_utils),
        ("ultralytics.utils.export", fake_utils_exp),
        ("ultralytics.utils.export.engine", fake_export_eng),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    w = tmp_path / "w.pt"
    w.write_bytes(b"pt")
    errs = []

    def worker():
        try:
            ex.ultralytics_export(w, _calib_audit={}, _dynamic_batch_only=True, quantize=8, dynamic=True)
        except RuntimeError as e:
            errs.append(str(e))

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start(); t2.start()
    t1.join(5); t2.join(5)
    assert len(errs) == 2
    assert FakeExporter.get_int8_calibration_dataloader is FakeExporter.get_int8_calibration_dataloader
    assert FakeExporter.get_int8_calibration_dataloader(None) == "ORIG_LOADER"
    assert fake_export_eng.torch2onnx is orig_t2o


def test_p2_a05_cli_and_inspection_reject_invalid_batch_and_dynamic_batch_only(tmp_path):
    """P2-A05: --batch 0 is rejected, --dynamic-batch-only requires --dynamic, and
    validate_inspection rejects variable spatial dims when dynamic_batch_only=True."""
    w = source_weights(tmp_path)
    with pytest.raises(SystemExit):
        ex.cli(["--weights", str(w), "--batch", "0"])
    with pytest.raises(SystemExit):
        ex.cli(["--weights", str(w), "--dynamic-batch-only"])

    prof_var = [[1, 3, 640, 640], [2, 3, 1280, 1280], [4, 3, 1280, 1280]]
    insp_var = inspection((-1, 84, -1), in_shape=(-1, 3, -1, -1), dynamic=True, profile=prof_var)
    with pytest.raises(ValueError, match="locked spatial"):
        ex.validate_inspection(insp_var, policy=ex.resolve_policy(16, None), imgsz=1280,
                               batch=4, dynamic=True, dynamic_batch_only=True)

    # P2-A05: minimum spatial height/width of 0 must be rejected
    prof_zero = [[1, 3, 0, 1280], [2, 3, 1280, 1280], [4, 3, 1280, 1280]]
    insp_zero = inspection((-1, 84, -1), in_shape=(-1, 3, -1, -1), dynamic=True, profile=prof_zero)
    with pytest.raises(ValueError, match="invalid dynamic spatial"):
        ex.validate_inspection(insp_zero, policy=ex.resolve_policy(16, None), batch=4, dynamic=True)

    # P2-A05: --verify-only --dynamic --dynamic-batch-only rejects variable spatial profile
    eng = tmp_path / "var.engine"
    eng.write_bytes(b"eng")
    a_ver = ex.cli(["--verify-only", str(eng), "--dynamic", "--dynamic-batch-only", "--imgsz", "1280", "--batch", "4"])
    with pytest.raises(ValueError, match="locked spatial"):
        ex.run(a_ver, inspect_fn=lambda e: insp_var, smoke_fn=lambda *a: {}, info=JP6)


def test_p1_a08_rejects_custom_test_holdout_and_forged_audit_counts(tmp_path):
    """P1-A08: Custom `test: holdout.txt` with byte-identical copy and audits claiming more
    unique images than in consumed_paths must be rejected."""
    d = tmp_path / "holdout_case"
    (d / "images" / "calibration").mkdir(parents=True)
    (d / "images" / "holdout").mkdir(parents=True)
    c = d / "images" / "calibration" / "c1.jpg"
    h = d / "images" / "holdout" / "h1.jpg"
    c.write_bytes(b"same-holdout-image-bytes")
    h.write_bytes(b"same-holdout-image-bytes")
    (d / "holdout.txt").write_text(f"{h}\n")
    (d / "calibration.yaml").write_text(
        f"path: {d}\ntrain: images/calibration\nval: images/calibration\ntest: holdout.txt\n"
    )
    with pytest.raises(ex.PolicyError, match="byte-identical"):
        ex.calibration_hash(d / "calibration.yaml", forbidden=())

    # Audit claiming 4 images with 0 or 1 paths in consumed_paths -> rejected
    d2 = tmp_path / "forged_audit"
    (d2 / "images" / "calibration").mkdir(parents=True)
    imgs = []
    for i in range(4):
        p = d2 / "images" / "calibration" / f"i{i}.jpg"
        p.write_bytes(f"img-{i}".encode())
        imgs.append(str(p.resolve()))
    (d2 / "calibration.yaml").write_text(f"path: {d2}\ntrain: images/calibration\nval: images/calibration\n")
    cal = ex.calibration_hash(d2 / "calibration.yaml", forbidden=())
    with pytest.raises(RuntimeError, match="missing consumed_paths"):
        ex.validate_calibration_audit(cal, {
            "dataset_paths_sha256": cal["paths_sha256"],
            "unique_images_consumed": 4,
            "consumed_paths": [],
        }, batch_size=1)
    with pytest.raises(RuntimeError, match="count mismatch"):
        ex.validate_calibration_audit(cal, {
            "dataset_paths_sha256": cal["paths_sha256"],
            "unique_images_consumed": 4,
            "consumed_paths": [imgs[0]],
        }, batch_size=1)

    # Round-3 P1-A08: empty consumed_paths_sha256 rejected
    with pytest.raises(RuntimeError, match="consumed_paths_sha256"):
        ex.validate_calibration_audit(cal, {
            "dataset_paths_sha256": cal["paths_sha256"],
            "unique_images_consumed": 4,
            "consumed_paths": imgs,
            "consumed_paths_sha256": "",
        }, batch_size=1)

    # Round-3 P1-A08: sibling .yml with DIFFERENT path root + relative split catches byte-identical copy
    other_root = tmp_path / "other_dataset_root"
    (other_root / "rel_val").mkdir(parents=True)
    (other_root / "rel_val" / "dup.jpg").write_bytes(b"img-0")  # identical to i0.jpg in d2!
    (d2 / "sibling_dataset.yml").write_text(f"path: {other_root}\nval: rel_val\n")
    with pytest.raises(ex.PolicyError, match="byte-identical"):
        ex.calibration_hash(d2 / "calibration.yaml", forbidden=())


def test_concurrent_build_log_handlers_are_isolated(tmp_path):
    """Bonus audit finding: concurrent build() calls must not leak ultralytics log warnings
    across each other's reports."""
    import logging
    import time

    w = source_weights(tmp_path)
    j1, c1 = ex.make_job(tmp_path / "w1", w, "t1")
    j2, c2 = ex.make_job(tmp_path / "w2", w, "t2")
    ul = logging.getLogger("ultralytics")
    results = {}

    def exp(tag):
        def _fn(weights, **kw):
            ul.warning(f"WARNING only-{tag}")
            time.sleep(0.05)
            out = Path(weights).with_suffix(".engine")
            out.write_bytes(tag.encode())
            return out.name
        return _fn

    t1 = threading.Thread(target=lambda: results.__setitem__("1", ex.build(c1, j1, {}, export_fn=exp("one"))))
    t2 = threading.Thread(target=lambda: results.__setitem__("2", ex.build(c2, j2, {}, export_fn=exp("two"))))
    t1.start(); t2.start()
    t1.join(5); t2.join(5)
    assert any("only-one" in w for w in results["1"]["warnings"])
    assert not any("only-two" in w for w in results["1"]["warnings"])
    assert any("only-two" in w for w in results["2"]["warnings"])
    assert not any("only-one" in w for w in results["2"]["warnings"])
