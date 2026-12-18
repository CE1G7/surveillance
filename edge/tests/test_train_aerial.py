"""CPU checks for 2B. No checkpoints, CUDA contexts, data downloads or fitting."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "train_aerial", Path(__file__).resolve().parents[1] / "tools/train_aerial.py"
)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def test_refuse_repo_and_symlink_into_repo(tmp_path):
    link = tmp_path / "outside"
    link.symlink_to(train.REPO, target_is_directory=True)
    for project in (train.REPO, train.REPO / "edge/runs", link / "runs"):
        with pytest.raises(ValueError, match="Git"):
            train.output_dir(project, "pilot")
    assert train.output_dir(tmp_path, "pilot") == tmp_path / "pilot"


@pytest.mark.parametrize("name", ["", ".", "..", "../pilot", "/tmp/escape", "a/b"])
def test_name_cannot_redirect_project(tmp_path, name):
    with pytest.raises(ValueError, match="name"):
        train.output_dir(tmp_path, name)


def test_refuse_existing_run_and_dangling_symlink(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "link").symlink_to(train.REPO / "missing")
    for name in ("old", "link"):
        with pytest.raises(FileExistsError):
            train.output_dir(tmp_path, name)


def test_controlled_pilot(tmp_path):
    options = train.train_options(train.parse_args([]), tmp_path / "pilot")
    assert options["model"] == "yolo26m-p2.yaml"
    assert (options["batch"], options["epochs"], options["imgsz"], options["workers"]) == (4, 2, 1280, 4)
    assert (options["seed"], options["optimizer"], options["lr0"]) == (42, "MuSGD", 0.0004)
    assert options["amp"] and options["cos_lr"] and options["deterministic"]
    assert options["patience"] == 20 and options["close_mosaic"] == 0
    assert options["copy_paste"] == options["erasing"] == options["flipud"] == 0.0
    assert (options["mosaic"], options["scale"], options["degrees"], options["fliplr"]) == (1, .5, 10, .5)
    assert (options["hsv_h"], options["hsv_s"], options["hsv_v"]) == (.015, .7, .4)


def test_options_override_and_budget_cap(tmp_path):
    args = train.parse_args(["--epochs", "80", "--arch", "yolo26s", "--batch", "8", "--no-amp"])
    options = train.train_options(args, tmp_path / "example")
    assert options["close_mosaic"] == 15 and options["batch"] == 8
    assert not options["amp"] and options["model"] == "yolo26s.yaml"
    for invalid in ("0", "81"):
        with pytest.raises(SystemExit):
            train.parse_args(["--epochs", invalid])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_metrics_and_loss_are_fatal(bad):
    for name in ("box_loss", "cls_loss", "l1_loss", "dfl_loss", "ap50", "fitness"):
        with pytest.raises(FloatingPointError, match=name):
            train.finite({"ok": 1.0, name: torch.tensor(bad)})


def test_estimate_counts_blocked_wait_once():
    epoch = dict(train_s=3600, val_s=450, train_wait_s=40, val_wait_s=5)
    estimate = train.estimate_80(epoch)
    assert estimate["one_arm_h"] == 90
    assert estimate["included_wait_h"] == 1
    assert estimate["two_equal_cost_arms_h"] == 180
    assert train.estimate_80(dict(epoch, overhead_s=45))["one_arm_h"] == 91


@pytest.mark.parametrize("arch", train.ARCHS)
def test_verify_synthetic_detector(arch):
    strides = [4, 8, 16, 32] if arch.endswith("-p2") else [8, 16, 32]
    model = SimpleNamespace(stride=torch.tensor(strides), yaml={"scale": arch[6]},
                            model=[SimpleNamespace(nc=2)], parameters=lambda: [torch.zeros(3, 5)])
    info = train.verify_arch(model, arch, 2)
    assert info["strides"] == strides and info["parameters"] == 15
    with pytest.raises(ValueError):
        train.verify_arch(model, arch, 1)
    model.stride = torch.tensor([16, 32])
    with pytest.raises(ValueError):
        train.verify_arch(model, arch, 2)


def test_verified_transfer_excludes_incompatible_shapes_and_unrelated_p2_layers():
    def model(classes):
        module = torch.nn.Module()
        module.model = torch.nn.ModuleDict({"0": torch.nn.Linear(2, 2), "19": torch.nn.BatchNorm1d(2),
                                           "23": torch.nn.Linear(2, classes)})
        return module

    src = model(80)
    src.model["19"].num_batches_tracked.fill_(7)
    dst = model(1)
    result = train.transfer(dst, src, p2=True)
    assert result["transferred"] == 2 and result["target_total"] == 9
    assert result["shape_matches"] == 7
    assert dst.model["0"].weight.equal(src.model["0"].weight)
    assert dst.model["19"].num_batches_tracked == 0
    assert train.transfer(dst, src, p2=False)["transferred"] == 7
    assert dst.model["19"].num_batches_tracked == 7


def test_person_not_class_average_or_first_row():
    metrics = SimpleNamespace(ap_class_index=[1, 0], class_result=lambda i: [(.9,) * 4, (.1, .2, .3, .4)][i])
    assert train.person_metrics(metrics) == dict(precision=.1, recall=.2, ap50=.3, ap50_95=.4)


def test_loader_counts_short_last_batch_and_resets():
    loader = train.TimedLoader([{"img": [1, 2]}, {"img": [3]}])
    for _ in range(2):
        assert len(list(loader)) == 2
        assert loader.images == 3 and loader.wait_s >= 0
