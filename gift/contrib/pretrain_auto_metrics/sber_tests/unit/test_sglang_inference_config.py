import pytest
from pydantic import ValidationError

from node_runner.src.config_model import SglangInferenceConfig

pytestmark = pytest.mark.unit


class TestLocalDpaReplicas:
    @pytest.mark.parametrize(
        "config,gpus_per_node,expected",
        [
            pytest.param({}, 8, 1, id="disabled-by-default"),
            pytest.param({"enable-dp-attention": True}, 8, 8, id="one-gpu-replicas"),
            pytest.param({"enable_dp_attention": True}, 8, 8, id="underscore-alias"),
            pytest.param({"tp-size": 4, "enable-dp-attention": True}, 8, 2, id="tp"),
            pytest.param({"pp-size": 4, "enable-dp-attention": True}, 8, 2, id="pp"),
            pytest.param(
                {"tp": 2, "pp": 2, "enable-dp-attention": True}, 8, 2, id="tp-pp"
            ),
            pytest.param(
                {"tp": 3, "enable-dp-attention": True}, 8, 2, id="unused-gpus"
            ),
            pytest.param({"tp": 8, "enable-dp-attention": True}, 8, 1, id="full-node"),
            pytest.param({"tp": 16, "enable-dp-attention": True}, 8, 1, id="multinode"),
            pytest.param(
                {"tp": 4, "enable-dp-attention": True}, 4, 1, id="four-gpu-node"
            ),
            pytest.param(
                {"tp": 4, "dp": 4, "enable-dp-attention": True},
                16,
                4,
                id="dp-shares-tp-gpus",
            ),
            pytest.param(
                {
                    "tp": 2,
                    "disaggregation-mode": "prefill",
                    "enable-dp-attention": True,
                },
                8,
                1,
                id="prefill",
            ),
            pytest.param(
                {"tp": 2, "disaggregation-mode": "decode", "enable-dp-attention": True},
                8,
                1,
                id="decode",
            ),
        ],
    )
    def test_replica_count_respects_gpu_slots_and_supported_modes(
        self, config, gpus_per_node, expected
    ):
        cfg = SglangInferenceConfig.model_validate(config)

        assert cfg.local_dpa_replicas(gpus_per_node) == expected

    @pytest.mark.parametrize("field", ["tp", "pp", "dp"])
    @pytest.mark.parametrize("value", [0, -1])
    def test_invalid_parallelism_is_rejected_before_layout(self, field, value):
        with pytest.raises(ValidationError, match=field):
            SglangInferenceConfig.model_validate(
                {field: value, "enable-dp-attention": True}
            )

    @pytest.mark.parametrize("value", [None, 2, "invalid"])
    def test_invalid_dpa_flag_is_rejected(self, value):
        with pytest.raises(ValidationError, match="enable-dp-attention"):
            SglangInferenceConfig.model_validate({"enable-dp-attention": value})

    @pytest.mark.parametrize("alias", ["enable-dp-attention", "enable_dp_attention"])
    @pytest.mark.parametrize("enabled", [True, False])
    def test_dpa_aliases_serialize_to_the_sglang_flag(self, alias, enabled):
        cfg = SglangInferenceConfig.model_validate({alias: enabled})

        args = cfg.to_bash_list()

        assert args.count("--enable-dp-attention") == int(enabled)
        assert "--enable_dp_attention" not in args
        assert not any("local-dpa" in arg or "local_dpa" in arg for arg in args)
