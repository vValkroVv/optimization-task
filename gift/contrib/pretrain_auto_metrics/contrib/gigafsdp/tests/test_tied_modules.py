"""Integration tests for tied modules sharing one shard region.

Tied modules (e.g. embed_tokens / lm_head) used to be stored twice: each
SuperTensorModule owned its own region of the flat buffers, weights were
copied once at init and gradients were summed and re-broadcast between the
copies every step (_sync_tied_modules). Now a tied group stores everything
once: secondaries alias the primary's shard region and re-register the
primary's flatten Parameter, gradients accumulate into the shared fp32 grad
region via reduce-scatter.

Tests here:

  * memory: the flat fp32 master buffer of a tied run is smaller than the
    untied one by exactly one shard, and `parameters()` yields one param less.
  * semantics: a tied run must be BIT-IDENTICAL to the OLD behavior emulated
    on top of an untied run (init copy + per-step grad sum into both copies),
    with clipping made a no-op (the old code double-counted the tied matrix in
    the grad norm, which was a bug — with a huge max_norm both paths clamp the
    coefficient to 1 and the comparison is exact).
  * the tied fqns stay equal in state_dict() and are both present (checkpoint
    format is unchanged).
  * buffer_count 1 vs 2 and determinism, as for the rest of GigaFSDP.
  * gradient accumulation: the shared first_reduce_scatter flag must direct-write
    only once per optimizer step and accumulate everywhere else.
  * loading: equal tied values load through both paths (utils helper and
    GigaFSDP.load_state_dict); diverged tied values raise instead of a silent
    last-writer-wins overwrite.

Run:
    cd gigafsdp
    torchrun --standalone --nproc_per_node=2 tests/test_tied_modules.py
    torchrun --standalone --nproc_per_node=8 tests/test_tied_modules.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from giga_fsdp import GigaFSDP

VOCAB = 32768
HIDDEN = 1024
N_BLOCKS = 3
BATCH = 8
SEQ = 32
MAX_NORM = 1e6


class Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return x + self.fc2(F.silu(self.fc1(x)))


class Embed(nn.Module):
    def __init__(self, vocab, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, hidden))

    def forward(self, ids):
        return F.embedding(ids, self.weight)


class Head(nn.Module):
    def __init__(self, vocab, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, hidden))

    def forward(self, x):
        return F.linear(x, self.weight)


class TinyLM(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.embed = Embed(VOCAB, HIDDEN)
        self.blocks = nn.ModuleList(Block(HIDDEN) for _ in range(N_BLOCKS))
        self.head = Head(VOCAB, HIDDEN)
        self.config = SimpleNamespace(
            tied_modules_groups=[["embed", "head"]] if tied else [[]]
        )

    def forward(self, ids, labels):
        x = self.embed(ids)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(x)
        loss = F.cross_entropy(logits.view(-1, VOCAB).float(), labels.view(-1))
        return loss, logits


def build_model(device, dtype, tied, seed=1234):
    g = torch.Generator().manual_seed(seed)
    model = TinyLM(tied)
    for p in model.parameters():
        with torch.no_grad():
            p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    return model.to(device=device, dtype=dtype)


def wrap_spec(model):
    return (
        [(model.embed, "embed")]
        + [(blk, f"blocks.{i}") for i, blk in enumerate(model.blocks)]
        + [(model.head, "head")]
    )


def make_data(device, n_iter, accum, rank):
    dg = torch.Generator().manual_seed(999 + rank)
    return [
        (torch.randint(0, VOCAB, (BATCH, SEQ), generator=dg).to(device),
         torch.randint(0, VOCAB, (BATCH, SEQ), generator=dg).to(device))
        for _ in range(n_iter * accum)
    ]


def run_config(device, rank, *, tied, emulate_legacy_tie=False, buffer_count=2,
               accum=1, zero_stage=3, n_iter=4, seed=1234, lr=0.05):
    dtype = torch.bfloat16
    torch.manual_seed(seed + rank)

    model = build_model(device, dtype, tied, seed=seed)
    fsdp = GigaFSDP(
        model,
        zero_stage=zero_stage,
        fsdp_process_group=None,
        model_parallel_process_group=None,
        param_dtype=dtype,
        gradient_accumulation_steps=accum,
        buffer_count=buffer_count,
        modules_to_wrap_with_names=wrap_spec(model),
        rogue_layer_norm_modules_with_names=None,
        layer_norm_module_cls=None,
        device_id=torch.cuda.current_device(),
    )

    embed_flat = fsdp._module.embed.flatten
    head_flat = fsdp._module.head.flatten

    if emulate_legacy_tie:
        assert not tied
        with torch.no_grad():
            head_flat.data.copy_(embed_flat.data)

    opt = torch.optim.SGD(fsdp.parameters(), lr=lr)

    micro = make_data(device, n_iter, accum, rank)
    losses = []
    k = 0
    for _ in range(n_iter):
        opt.zero_grad(set_to_none=False)
        for _ in range(accum):
            ids, labels = micro[k]
            k += 1
            loss, _ = fsdp(ids, labels)
            assert torch.isfinite(loss), f"non-finite loss: {loss.item()}"
            losses.append(loss.item())
            loss.backward()
        if emulate_legacy_tie:
            with torch.no_grad():
                g = embed_flat.grad + head_flat.grad
                embed_flat.grad.copy_(g)
                head_flat.grad.copy_(g)
        fsdp.clip_grad_norm_(MAX_NORM)
        opt.step()

    flat_buffer_bytes = (
        fsdp._main_parameter.numel() * fsdp._main_parameter.element_size()
        + (fsdp._main_parameter.grad.numel() * fsdp._main_parameter.grad.element_size()
           if fsdp._main_parameter.grad is not None else 0)
        + fsdp._main_parameter_bit16.numel() * fsdp._main_parameter_bit16.element_size()
    )
    info = {
        "main_parameter_numel": fsdp._main_parameter.numel(),
        "flat_buffer_bytes": flat_buffer_bytes,
        "n_params": sum(1 for _ in fsdp.parameters()),
        "flatten_shared": embed_flat is head_flat,
        "losses": losses,
    }

    sd = fsdp.state_dict()
    local_sd = fsdp.local_state_dict()
    info["local_keys"] = sorted(k_ for k_ in local_sd.keys() if k_ != "meta")
    out = None
    if rank == 0:
        out = {k_: v.detach().float().cpu()
               for k_, v in sd.items() if isinstance(v, torch.Tensor)}

    del fsdp, model, opt
    torch.cuda.empty_cache()
    dist.barrier()
    return out, info


def compare(a, b, label, rank, failures, exact=True, tol=2e-2):
    if rank != 0:
        return
    if a is None or b is None:
        failures.append(f"{label}: missing state_dict")
        return
    if a.keys() != b.keys():
        failures.append(f"{label}: different parameter sets "
                        f"({sorted(set(a) ^ set(b))})")
        return
    for name in a:
        x, y = a[name], b[name]
        ok = torch.equal(x, y) if exact else torch.allclose(x, y, atol=tol, rtol=tol)
        if not ok:
            d = (x - y).abs().max().item()
            failures.append(f"{label}: '{name}' differs (max |d| = {d:.3e})")
            return


def main():
    if not torch.cuda.is_available():
        print("CUDA required")
        return 0
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", rank % torch.cuda.device_count())
    torch.cuda.set_device(device)

    failures = []

    def note(msg):
        if rank == 0:
            print(msg, flush=True)

    # --- 1. memory: tied run stores the pair once ----------------------------
    note("[1] memory: one shard region and one Parameter per tied group")
    tied_sd, tied_info = run_config(device, rank, tied=True)
    untied_sd, untied_info = run_config(device, rank, tied=False)

    shard_numel = (VOCAB * HIDDEN + world - 1) // world  # padded to world size
    saved = untied_info["main_parameter_numel"] - tied_info["main_parameter_numel"]
    if saved != shard_numel:
        failures.append(f"main_parameter shrank by {saved}, expected {shard_numel}")

    # fp32 master (4 B) + fp32 grad (4 B) + bf16 mirror (2 B) per element of
    # the deduplicated shard; SGD w/o momentum has no per-param state on top
    saved_bytes = untied_info["flat_buffer_bytes"] - tied_info["flat_buffer_bytes"]
    expected_saved_bytes = shard_numel * (4 + 4 + 2)
    if saved_bytes != expected_saved_bytes:
        failures.append(f"flat buffers shrank by {saved_bytes} B, "
                        f"expected {expected_saved_bytes} B")
    note(f"    flat buffers per rank: untied "
         f"{untied_info['flat_buffer_bytes'] / 2**20:.1f} MB -> tied "
         f"{tied_info['flat_buffer_bytes'] / 2**20:.1f} MB "
         f"(saved {saved_bytes / 2**20:.1f} MB; with Adam the saving would be "
         f"{(saved_bytes + 8 * shard_numel) / 2**20:.1f} MB)")
    if untied_info["n_params"] - tied_info["n_params"] != 1:
        failures.append(f"parameters(): expected exactly one param less, got "
                        f"{untied_info['n_params']} -> {tied_info['n_params']}")
    if not tied_info["flatten_shared"]:
        failures.append("embed.flatten and head.flatten are different Parameter objects")
    if tied_info["local_keys"] != untied_info["local_keys"]:
        failures.append(f"local_state_dict keys changed under tying: "
                        f"{tied_info['local_keys']} vs {untied_info['local_keys']}")

    # --- 2. tied weights stay equal and both fqns are saved ------------------
    note("[2] state_dict: tied fqns present and equal after training")
    if rank == 0:
        if "embed.weight" not in tied_sd or "head.weight" not in tied_sd:
            failures.append("state_dict lost a tied fqn")
        elif not torch.equal(tied_sd["embed.weight"], tied_sd["head.weight"]):
            failures.append("tied weights diverged after training")

    # --- 3. semantics: bit-identical to the emulated legacy behavior ---------
    note("[3] semantics: tied == legacy(init copy + grad sync) emulated on untied")
    legacy_sd, _ = run_config(device, rank, tied=False, emulate_legacy_tie=True)
    if rank == 0 and legacy_sd is not None:
        # legacy has two physical copies; both must equal the shared tied matrix
        pairs = [("embed.weight", "embed.weight"), ("head.weight", "head.weight")]
        for tied_key, legacy_key in pairs:
            if not torch.equal(tied_sd[tied_key], legacy_sd[legacy_key]):
                d = (tied_sd[tied_key] - legacy_sd[legacy_key]).abs().max().item()
                failures.append(f"tied vs legacy: '{tied_key}' differs (max |d| = {d:.3e})")
        for name in tied_sd:
            if name in ("embed.weight", "head.weight"):
                continue
            if not torch.equal(tied_sd[name], legacy_sd[name]):
                d = (tied_sd[name] - legacy_sd[name]).abs().max().item()
                failures.append(f"tied vs legacy: '{name}' differs (max |d| = {d:.3e})")

    # --- 4. buffer pool size must not matter ---------------------------------
    note("[4] tied: buffer_count 1 vs 2 must be bit-identical")
    b1_sd, _ = run_config(device, rank, tied=True, buffer_count=1)
    compare(tied_sd, b1_sd, "tied buffer_count 1 vs 2", rank, failures, exact=True)

    # --- 5. determinism -------------------------------------------------------
    note("[5] tied: same config twice must be bit-identical")
    again_sd, _ = run_config(device, rank, tied=True)
    compare(tied_sd, again_sd, "tied determinism", rank, failures, exact=True)

    # --- 6. gradient accumulation: shared first_reduce_scatter flag ----------
    note("[6] tied: accum=2 == legacy accum=2 (direct-write once per step)")
    tied_acc_sd, tied_acc_info = run_config(device, rank, tied=True, accum=2)
    legacy_acc_sd, _ = run_config(device, rank, tied=False, emulate_legacy_tie=True, accum=2)
    if not all(v == v for v in tied_acc_info["losses"]):
        failures.append("tied accum=2: NaN loss")
    if rank == 0 and tied_acc_sd is not None:
        for name in tied_acc_sd:
            if not torch.equal(tied_acc_sd[name], legacy_acc_sd[name]):
                d = (tied_acc_sd[name] - legacy_acc_sd[name]).abs().max().item()
                failures.append(f"accum=2 tied vs legacy: '{name}' differs (max |d| = {d:.3e})")
                break

    # --- 7. zero_stage=2 ------------------------------------------------------
    note("[7] tied: zero_stage=2 == legacy zero_stage=2")
    z2_sd, _ = run_config(device, rank, tied=True, zero_stage=2)
    z2_legacy_sd, _ = run_config(device, rank, tied=False, emulate_legacy_tie=True, zero_stage=2)
    if rank == 0 and z2_sd is not None:
        for name in z2_sd:
            if not torch.equal(z2_sd[name], z2_legacy_sd[name]):
                d = (z2_sd[name] - z2_legacy_sd[name]).abs().max().item()
                failures.append(f"zero2 tied vs legacy: '{name}' differs (max |d| = {d:.3e})")
                break

    # --- 8. loading diverged tied weights must fail loudly --------------------
    note("[8] load: diverged tied values raise instead of last-writer-wins")
    from giga_fsdp.utils import load_gigafsdp_model_state_dict

    dtype = torch.bfloat16
    model = build_model(device, dtype, tied=True)
    fsdp = GigaFSDP(
        model,
        zero_stage=3,
        fsdp_process_group=None,
        model_parallel_process_group=None,
        param_dtype=dtype,
        gradient_accumulation_steps=1,
        buffer_count=2,
        modules_to_wrap_with_names=wrap_spec(model),
        rogue_layer_norm_modules_with_names=None,
        layer_norm_module_cls=None,
        device_id=torch.cuda.current_device(),
    )
    local_sd = {k_: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k_, v in fsdp.local_state_dict().items()}
    embed_key, head_key = "_module.embed.flatten", "_module.head.flatten"
    if embed_key not in local_sd or head_key not in local_sd:
        failures.append(f"local_state_dict lost tied keys: {sorted(local_sd)}")
    else:
        holder = nn.Module()
        holder.add_module("model", fsdp)
        # equal tied values: both load paths must keep working
        try:
            load_gigafsdp_model_state_dict(
                holder, {f"model.{k_}": v for k_, v in local_sd.items()})
            fsdp.load_state_dict({k_: (v.clone() if isinstance(v, torch.Tensor) else v)
                                  for k_, v in local_sd.items()})
        except Exception as e:  # noqa: BLE001
            failures.append(f"loading EQUAL tied weights must not fail: {e}")
        # diverged secondary: both load paths must raise, not silently overwrite
        diverged = {f"model.{k_}": v for k_, v in local_sd.items()}
        diverged[f"model.{head_key}"] = local_sd[head_key] + 1.0
        try:
            load_gigafsdp_model_state_dict(holder, diverged)
            failures.append("load_gigafsdp_model_state_dict loaded diverged tied weights silently")
        except RuntimeError:
            pass
        bad_local = dict(local_sd)
        bad_local[head_key] = local_sd[head_key] + 1.0
        try:
            fsdp.load_state_dict(bad_local)
            failures.append("GigaFSDP.load_state_dict loaded diverged tied weights silently")
        except RuntimeError:
            pass
    del fsdp, model
    torch.cuda.empty_cache()
    dist.barrier()

    flag = torch.tensor([len(failures)], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM)
    if failures:
        for f in failures:
            print(f"[rank {rank}] FAIL {f}", flush=True)
    dist.barrier()
    if rank == 0:
        print(f"\nworld_size={world}: "
              f"{'ALL PASSED' if flag.item() == 0 else f'{flag.item()} FAILURES'}",
              flush=True)
    dist.destroy_process_group()
    return 1 if flag.item() else 0


if __name__ == "__main__":
    sys.exit(main())
