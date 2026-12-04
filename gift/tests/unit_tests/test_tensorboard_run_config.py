"""Startup config records use the written schema and real TensorBoard events."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from torchtitan.components.metrics import (
    BaseLogger,
    LoggerContainer,
    MetricsProcessor,
    TensorBoardLogger,
)
from torchtitan.config.build import prepare_document
from torchtitan.config.cli import load_document
from torchtitan.config.save import get_typed_document
from torchtitan.config.schema.components.metrics import MetricsProcessorConfig


def snapshot():
    document, _ = load_document(
        "configs/experiments/gift_moe_debug.yaml", [("optimizer.lr", "0.002")]
    )
    prepared = prepare_document(document)
    return get_typed_document(prepared.trainer_config, prepared.model_section)


def config_events(path):
    events = EventAccumulator(str(path)).Reload()
    tags = [tag for tag in events.Tags()["tensors"] if "run_config/" in tag]
    return {tag: events.Tensors(tag) for tag in tags}


def test_config_round_trips_from_event_file_before_close(tmp_path):
    config = snapshot()
    backend = TensorBoardLogger(str(tmp_path), tag="train")
    container = LoggerContainer()
    container.add_logger(BaseLogger())
    container.add_logger(backend)
    processor = object.__new__(MetricsProcessor)
    processor.logger = container
    try:
        processor.log_config(config)
        records = config_events(tmp_path)
        assert len(records) == 1
        tag, events = next(iter(records.items()))
        assert tag.startswith("train/run_config/")
        assert len(events) == 1
        assert events[0].step == 0
        markdown = events[0].tensor_proto.string_val[0].decode("utf-8")
        assert markdown.startswith("```yaml\n")
        assert markdown.endswith("\n```")
        assert (
            yaml.safe_load(markdown.removeprefix("```yaml\n").removesuffix("\n```"))
            == config
        )
        assert config["optimizer"]["lr"] == 0.002
        assert "model_spec" not in config
        model = config["model"]["config"]
        assert model["type"] == "gift_moe"
        assert model["blocks"]["mla_moe"]["moe"]["experts"]["num_experts"] == 8
        assert model["layers"][1] == {"block": "mla_moe", "repeat": 5}
        assert model["mtp"]["layers"] == [{"block": "mla_moe", "repeat": 2}]
        backend.log({"loss": 1.0}, 1)
        backend.writer.flush()
        assert len(config_events(tmp_path)) == 1
    finally:
        processor.logger.close()


def test_new_launch_in_same_logdir_keeps_both_configs(tmp_path):
    config = snapshot()
    for lr in (0.001, 0.002):
        config["optimizer"]["lr"] = lr
        backend = TensorBoardLogger(str(tmp_path))
        backend.log_config(config)
        backend.close()
    records = config_events(tmp_path)
    assert len(records) == 2
    assert all(len(events) == 1 for events in records.values())


def test_disabled_logger_does_not_serialize_config(monkeypatch):
    def unexpected(config):
        raise AssertionError("disabled logger must not serialize")

    monkeypatch.setattr("torchtitan.components.metrics.dump_yaml", unexpected)
    container = LoggerContainer()
    container.add_logger(BaseLogger())
    container.log_config(snapshot())


@pytest.mark.parametrize(
    "rank,schedule,all_ranks,expected",
    [
        (0, "1F1B", False, False),
        (6, "1F1B", False, True),
        (0, "ZBVZeroBubble", False, True),
        (0, "1F1B", True, True),
    ],
)
def test_config_uses_existing_pipeline_rank_policy(
    tmp_path, monkeypatch, rank, schedule, all_ranks, expected
):
    monkeypatch.setattr("torch.distributed.get_rank", lambda: rank)
    processor = object.__new__(MetricsProcessor)
    backend = processor._build_metric_logger(
        config=MetricsProcessorConfig(
            enable_tensorboard=True, save_for_all_ranks=all_ranks
        ),
        parallel_dims=SimpleNamespace(pp_enabled=True, pp=4, world_size=8),
        dump_folder=str(tmp_path),
        pp_schedule=schedule,
    )
    try:
        backend.log_config(snapshot())
        files = list(tmp_path.rglob("events.out.tfevents.*"))
        assert bool(files) == expected
        if files:
            assert len(config_events(files[0].parent)) == 1
    finally:
        backend.close()


def test_rl_processor_forwards_config(tmp_path):
    pytest.importorskip("vllm", reason="RL package initialization requires vLLM")
    from torchtitan.experiments.rl.observability.metrics.processor import (
        MetricsProcessor as RLProcessor,
    )

    processor = object.__new__(RLProcessor)
    backend = TensorBoardLogger(str(tmp_path))
    processor._backends = [BaseLogger(), backend]
    try:
        processor.log_config(snapshot())
        assert len(config_events(tmp_path)) == 1
    finally:
        backend.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_entrypoint_captures_config_before_runtime_mutation(monkeypatch, enabled):
    import torchtitan.train as train

    document, _ = load_document("configs/experiments/gift_moe_debug.yaml")
    config = prepare_document(document).trainer_config
    config.metrics.enable_tensorboard = enabled
    expected = get_typed_document(config, document.data["model"])
    trainer = Mock()

    def build(self):
        self.training.seq_len = 17
        return trainer

    monkeypatch.setattr(type(config), "build", build)
    monkeypatch.setattr(train, "init_logger", Mock())
    monkeypatch.setattr(train.sl, "init_structured_logger", Mock())
    monkeypatch.setattr(train.sl, "log_trace_instant", Mock())
    monkeypatch.setattr(train, "save_loaded_run_bundle", Mock())
    monkeypatch.setattr(
        train,
        "load_trainer_config",
        lambda *args, **kwargs: SimpleNamespace(
            trainer_config=config, source_document=document.data
        ),
    )
    monkeypatch.setattr(train.torch.distributed, "is_initialized", lambda: False)
    train.main(["configs/experiments/gift_moe_debug.yaml"])
    if enabled:
        trainer.metrics_processor.log_config.assert_called_once_with(expected)
        assert expected["training"]["seq_len"] != config.training.seq_len
    else:
        trainer.metrics_processor.log_config.assert_not_called()
    trainer.train.assert_called_once()
    trainer.close.assert_called_once()


@pytest.mark.parametrize(
    "experiment",
    [
        "gift_moe_debug_mds.yaml",
        "gift_3_5_debug_varlen.yaml",
        "gift_4_debug.yaml",
        "gift_moe_streaming_debug.yaml",
        "gift_3_5_700b.yaml",
        "gift_4_700b.yaml",
        "gift_moe_3b_hybridep_fp8_compile_pp.yaml",
    ],
)
def test_training_presets_enable_tensorboard_with_explicit_opt_out(
    experiment, tmp_path
):
    path = f"configs/experiments/{experiment}"
    document, _ = load_document(path)
    assert prepare_document(document).trainer_config.metrics.enable_tensorboard

    document, _ = load_document(path, [("metrics.enable_tensorboard", "false")])
    assert not prepare_document(document).trainer_config.metrics.enable_tensorboard

    override = tmp_path / "without_tensorboard.yaml"
    source = Path(path).resolve().as_posix()
    override.write_text(
        f"config_version: 1\nimports:\n  - {source}\n"
        "metrics:\n  enable_tensorboard: false\n"
    )
    document, _ = load_document(str(override))
    config = prepare_document(document).trainer_config.metrics
    assert not config.enable_tensorboard
    processor = object.__new__(MetricsProcessor)
    backend = processor._build_metric_logger(
        config=config,
        parallel_dims=SimpleNamespace(),
        dump_folder=str(tmp_path / "outputs"),
        pp_schedule="1F1B",
    )
    backend.close()
    assert not (tmp_path / "outputs").exists()
