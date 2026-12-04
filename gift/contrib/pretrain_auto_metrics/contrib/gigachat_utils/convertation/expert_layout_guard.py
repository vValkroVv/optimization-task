"""Post-export check that the routed experts were not permuted by accident.

The expert layouts are pure permutations, so a spurious one keeps every shape and every tensor
norm and passes any structural check. What it does not keep is the *separation* between a trained
expert's gate and up projections: a wrong permutation reshuffles their rows together, and the two
end up with the same standard deviation to several digits.

That signature also holds for an untrained model, where gate and up are drawn from one
distribution. So the routed experts are not judged on their own but against the dense MLPs of the
same export, which no layout conversion ever touches: a model whose dense layers show a clear
gate/up separation and whose routed experts show none has had its experts permuted.

Run over a finished export::

    python -m expert_layout_guard /path/to/export
"""
import argparse
import json
import logging
import os
import re
import typing as tp

import torch

logger = logging.getLogger(__name__)

# Separations are measured in units of their own sampling noise, so the thresholds do not depend
# on tensor sizes: two projections drawn from one distribution sit at z ~ 1 whatever their shape.
# How far a dense MLP must stand out before the model counts as trained enough to judge.
DENSE_TRAINED_MIN_Z = 8.0
# Below this the routed experts' gate and up are statistically indistinguishable, which training
# does not produce. Two real 37B exports of the same run: 0.7 with one spurious sonic -> ggemm
# pass, 18.9 without it (dense 76.6 and 213.0).
ROUTED_FLAT_Z = 4.0
# Second trigger for a small model, whose experts hold too few weights to reach ROUTED_FLAT_Z on
# their own: the same two exports sit at a dense-to-routed ratio of 106 and 11.
FLAT_RATIO = 50.0

_ROUTED = re.compile(r"^(model\.layers\.\d+\.mlp\.experts\.\d+)\.(gate|up)_proj\.weight$")
_DENSE = re.compile(r"^(model\.layers\.\d+\.mlp(?:\.shared_experts)?)\.(gate|up)_proj\.weight$")


class ExpertLayoutError(RuntimeError):
    """The exported routed experts look permuted."""


def _separations(names_to_tensor: tp.Callable[[str], torch.Tensor],
                 names: tp.Iterable[str], pattern: re.Pattern) -> tp.List[float]:
    """|std(gate) - std(up)| of every matching projection pair, in units of its sampling noise."""
    pairs: tp.Dict[str, tp.Dict[str, str]] = {}
    for name in names:
        m = pattern.match(name)
        if m is not None:
            pairs.setdefault(m.group(1), {})[m.group(2)] = name
    out = []
    for parts in pairs.values():
        if len(parts) != 2:
            continue
        gate = names_to_tensor(parts["gate"]).float()
        up = names_to_tensor(parts["up"]).float()
        s_gate, s_up = float(gate.std()), float(up.std())
        mean = 0.5 * (s_gate + s_up)
        # relative error of a standard deviation estimated from n samples is ~1/sqrt(2n)
        noise = (0.5 / gate.numel() + 0.5 / up.numel()) ** 0.5
        if mean > 0 and noise > 0:
            out.append(abs(s_gate - s_up) / mean / noise)
    return out


def _median(values: tp.Sequence[float]) -> float:
    return float(torch.tensor(list(values)).median()) if values else 0.0


def verdict(routed_z: float, dense_z: float,
            have_routed: bool = True, have_dense: bool = True) -> str:
    """``"ok"`` / ``"routed experts look permuted"`` / ``"not checked"`` from the two separations."""
    if not have_routed or not have_dense or dense_z < DENSE_TRAINED_MIN_Z:
        return "not checked"
    if routed_z < ROUTED_FLAT_Z or routed_z * FLAT_RATIO < dense_z:
        return "routed experts look permuted"
    return "ok"


def expert_layout_report(names_to_tensor: tp.Callable[[str], torch.Tensor],
                         names: tp.Iterable[str]) -> tp.Dict[str, tp.Any]:
    names = list(names)
    routed = _separations(names_to_tensor, names, _ROUTED)
    dense = _separations(names_to_tensor, names, _DENSE)
    routed_z, dense_z = _median(routed), _median(dense)
    return {"verdict": verdict(routed_z, dense_z, bool(routed), bool(dense)),
            "routed_z": routed_z, "dense_z": dense_z,
            "num_routed_pairs": len(routed), "num_dense_pairs": len(dense)}


def check_exported_expert_layout(names_to_tensor, names, *, strict: bool = True) -> tp.Dict[str, tp.Any]:
    report = expert_layout_report(names_to_tensor, names)
    if report["verdict"] == "ok":
        logger.info("expert layout check: ok (routed %.1f vs dense %.1f sigma of gate/up separation)",
                    report["routed_z"], report["dense_z"])
        return report
    if report["verdict"] == "not checked":
        logger.info("expert layout check: skipped (%d routed / %d dense projection pairs, dense "
                    "separation %.1f sigma below %.0f -- too close to init to judge)",
                    report["num_routed_pairs"], report["num_dense_pairs"],
                    report["dense_z"], DENSE_TRAINED_MIN_Z)
        return report
    message = (
        f"Exported routed experts separate gate from up by {report['routed_z']:.1f} sigma while the "
        f"dense MLPs of the same export separate them by {report['dense_z']:.1f}. A permutation "
        f"applied to the experts mixes their gate and up rows together and flattens exactly this "
        f"difference, so the export very likely undid, or applied, an expert layout conversion that "
        f"was not called for. Check expert_weight_layout in the checkpoint config.")
    if strict:
        raise ExpertLayoutError(message)
    logger.warning(message)
    return report


def check_export_dir(path: str, *, strict: bool = True) -> tp.Dict[str, tp.Any]:
    from safetensors import safe_open

    index_path = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = {}
        for shard in sorted(f for f in os.listdir(path) if f.endswith(".safetensors")):
            with safe_open(os.path.join(path, shard), framework="pt") as f:
                weight_map.update({k: shard for k in f.keys()})

    handles: tp.Dict[str, tp.Any] = {}

    def get(name: str) -> torch.Tensor:
        shard = weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(os.path.join(path, shard), framework="pt")
        return handles[shard].get_tensor(name)

    try:
        return check_exported_expert_layout(get, weight_map.keys(), strict=strict)
    finally:
        for handle in handles.values():
            getattr(handle, "__exit__", lambda *a: None)(None, None, None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir")
    parser.add_argument("--warn-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = check_export_dir(args.export_dir, strict=False)
    print(json.dumps(report, indent=2))
    return 0 if args.warn_only or report["verdict"] != "routed experts look permuted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
