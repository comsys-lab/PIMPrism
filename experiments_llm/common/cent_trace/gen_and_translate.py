"""CENT trace generator and 1:1 PIMPrism trace translator."""

import os
import argparse
import pathlib
import sys
import types

from common.models import MODELS

CENT_SIM_DIR = pathlib.Path(os.environ.get("PIMPRISM_CENT_DIR", "")) / "cent_simulation"


def install_torch_shim():
    """Install a minimal torch shim so CENT --only-trace runs without PyTorch tensors."""
    if "torch" in sys.modules:
        return
    torch = types.ModuleType("torch")

    class FakeTensor:
        def __init__(self, shape=(), val=0):
            if isinstance(shape, (list, tuple)):
                self.shape = tuple(shape)
            else:
                self.shape = ()
                val = shape
            self._val = val

        def __int__(self):
            return int(self._val)

        def __add__(self, other):
            return self._val + int(other)

        def __sub__(self, other):
            return self._val - int(other)

        def item(self):
            return self._val

        def float(self):
            return self

        @property
        def T(self):
            return FakeTensor(self.shape[::-1], self._val)

        def reshape(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            total = 1
            for d in self.shape:
                total *= d
            if -1 in shape:
                known = 1
                for d in shape:
                    if d != -1:
                        known *= d
                shape = tuple((total // known if d == -1 else d) for d in shape)
            return FakeTensor(shape, self._val)

        def __getitem__(self, idx):
            return FakeTensor(self.shape[1:] if len(self.shape) > 1 else (), self._val)

    torch.Size = tuple
    torch.Tensor = FakeTensor
    torch.zeros = lambda shape, *a, **kw: FakeTensor(shape)
    torch.tensor = lambda v, *a, **kw: FakeTensor((), v)
    torch.linspace = lambda a, b, n: FakeTensor((n,))
    torch.sigmoid = lambda x: x
    torch.cat = lambda seq, *a, **kw: seq[0]
    torch.equal = lambda a, b: True

    mp = types.ModuleType("torch.multiprocessing")
    mp.set_sharing_strategy = lambda s: None
    torch.multiprocessing = mp

    nn = types.ModuleType("torch.nn")
    F = types.ModuleType("torch.nn.functional")
    nn.functional = F
    torch.nn = nn

    sys.modules["torch"] = torch
    sys.modules["torch.multiprocessing"] = mp
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = F


def _reverse_bits_32(x: int) -> int:
    res = 0
    for i in range(32):
        if (x >> i) & 1:
            res |= 1 << (31 - i)
    return res


def cent_mask_to_pimprism_mask32(mask_str: str) -> int:
    mask32 = int(mask_str, 0) if mask_str.startswith(("0x", "0X")) else int(mask_str)
    return _reverse_bits_32(mask32 & 0xFFFFFFFF)


def encode_chrabaroco_addr(ch: int, bank16: int, row: int, col_burst: int) -> int:
    ch = ch % 32
    bank16 = bank16 % 16
    row = row % 16384
    col_burst = col_burst % 64
    return (((((ch << 4) | bank16) << 14) | row) << 6 | col_burst) << 5


def generate_cent_decoder_trace(model_name: str, seqlen: int, trace_path: pathlib.Path) -> None:
    """Generate a single-decoder-layer CENT trace using CENT's TransformerBlockLlama."""
    install_torch_shim()
    if str(CENT_SIM_DIR) not in sys.path:
        sys.path.insert(0, str(CENT_SIM_DIR))
    from Llama import TransformerBlockLlama
    import torch

    m = MODELS[model_name]
    hd = m["head_dim"]
    dim = m["dim"]

    args = argparse.Namespace(
        filename=None,
        model=model_name.lower(),
        GEMV="reuse-GB",
        reuse_size=32,
        DRAM_column=1024,
        DRAM_row=1024 * 16,
        burst_length=16,
        num_banks=16,
        num_channels=32,
        max_seq_len=4096,
        threads=16,
        pim_memory_mapping=False,
        pim_compute=False,
        trace_prepare=False,
        trace_norm=False,
        trace_fc_kqvo=False,
        trace_attention=False,
        trace_softmax=False,
        trace_fc_ffn=False,
        trace_activation=False,
        op_trace=True,
        only_trace=True,
        embedding=False,
        Llama=(m["cent_model_type"] == "Llama"),
        Llama_GQA=(m["cent_model_type"] == "Llama_GQA"),
        BLOOM=False,
        OPT_66B=False,
        GPT3_175B=False,
        GPT3_175B_TP_8=False,
        only_FC=False,
        double_bank=False,
        quad_bank=False,
        multi_tb_per_device=False,
        ffn_dim=m["ffn_dim"],
        n_heads=m["n_heads"],
        n_kv_heads=m["n_kv_heads"],
        model_parallel=True,
        pipeline_parallel=False,
        channels_per_block=32,
        FC_devices=m["cent_fc_devices"],
        seqlen=seqlen,
        trace_file=str(trace_path),
        inter_device_attention=False,
    )

    dic_model = {
        "TP_param": torch.tensor(1),
        "dim": torch.tensor(dim),
        "n_heads": torch.tensor(m["n_heads"]),
        "x": torch.zeros((1, 1, dim)),
        "SANorm": torch.zeros(dim),
        "FFNNorm": torch.zeros(dim),
        "sa": torch.zeros((1, 1, dim)),
        "h": torch.zeros((1, 1, dim)),
        "out": torch.zeros((1, 1, dim)),
        "wq": torch.zeros((dim, dim)),
        "wk": torch.zeros((hd * m["n_kv_heads"], dim)),
        "wv": torch.zeros((hd * m["n_kv_heads"], dim)),
        "xq": torch.zeros((1, 1, dim)),
        "xk": torch.zeros((1, 1, hd * m["n_heads"])),
        "xv": torch.zeros((1, 1, hd * m["n_heads"])),
        "start_pos": torch.tensor(seqlen - 1),
        "cache_k": torch.zeros((1, seqlen, m["n_kv_heads"], hd)),
        "cache_v": torch.zeros((1, seqlen, m["n_kv_heads"], hd)),
        "scores": torch.zeros((1, m["n_heads"], 1, seqlen)),
        "output": torch.zeros((1, 1, dim)),
        "wo": torch.zeros((dim, dim)),
        "w1": torch.zeros((m["ffn_dim"], dim)),
        "w3": torch.zeros((m["ffn_dim"], dim)),
        "w2": torch.zeros((dim, m["ffn_dim"])),
        "ffn": torch.zeros((1, 1, dim)),
    }
    if m["cent_model_type"] == "Llama_GQA":
        dic_model["n_kv_heads"] = torch.tensor(m["n_kv_heads"])

    tb = TransformerBlockLlama(dic_model, args)
    tb.memory_mapping()
    tb.trace_only()
    tb.finish()
    tb.file.close()


def translate_cent_to_exact_trace(cent_trace: pathlib.Path, out_trace: pathlib.Path) -> None:
    """Translate a 32-channel CENT trace 1:1 into PIMPrism CENT-mode AiMPacketTrace format."""
    rw_col = 0
    with open(cent_trace) as fin, open(out_trace, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            if toks[0] in ("R", "W"):
                if len(toks) >= 5 and toks[1] == "MEM":
                    ch = int(toks[2]) % 32
                    bank = int(toks[3])
                    row = int(toks[4])
                    addr = encode_chrabaroco_addr(ch, bank, row, rw_col % 64)
                    rw_col += 1
                    fout.write(f"{toks[0]} {addr}\n")
                else:
                    fout.write("NOP\n")
                continue

            if toks[0] != "AiM":
                continue

            op = toks[1]
            if op == "SYNC":
                fout.write("SYNC\n")
            elif op in ("EOC", "ISR_EOC"):
                fout.write("EOC\n")
            elif op == "EWADD":
                fout.write("EWADD 0 0 0 0 0 0 1\n")
            elif op == "WR_BIAS":
                ch_mask = cent_mask_to_pimprism_mask32(toks[3])
                fout.write(f"WR_BIAS {ch_mask} 1\n")
            elif op == "RD_MAC":
                ch_mask = cent_mask_to_pimprism_mask32(toks[3])
                fout.write(f"RD_MAC {ch_mask} 1\n")
            elif op == "RD_AF":
                ch_mask = cent_mask_to_pimprism_mask32(toks[3])
                fout.write(f"RD_AF {ch_mask} 1\n")
            elif op == "WR_GB":
                op_size = int(toks[2])
                ch_mask = cent_mask_to_pimprism_mask32(toks[4])
                fout.write(f"WR_GB {ch_mask} {op_size}\n")
            elif op == "MAC_ABK":
                op_size = int(toks[2])
                ch_mask = cent_mask_to_pimprism_mask32(toks[3])
                row = int(toks[4]) % 16384
                fout.write(f"MAC_ABK {ch_mask} 0 0 0 {row} 0 {op_size}\n")
            elif op == "EWMUL":
                op_size = int(toks[2])
                ch_mask = cent_mask_to_pimprism_mask32(toks[3])
                row = int(toks[4]) % 16384
                fout.write(f"EWMUL {ch_mask} 0 0 0 {row} 0 {op_size}\n")
            elif op in ("COPY_BKGB", "COPY_GBBK"):
                op_size = int(toks[2])
                ch_mask = cent_mask_to_pimprism_mask32(toks[3])
                bank = int(toks[4]) % 16
                row = int(toks[5]) % 16384
                addr = encode_chrabaroco_addr(0, bank, row, 0)
                fout.write(f"{op} {ch_mask} 0 0 0 0 0 {addr} {op_size}\n")
            elif op == "WR_ABK":
                ch_mask = cent_mask_to_pimprism_mask32(toks[3])
                row = int(toks[4]) % 16384
                fout.write(f"WR_BK {ch_mask} 0 0 0 {row} 0 1\n")
            elif op == "AF":
                ch_mask = cent_mask_to_pimprism_mask32(toks[2])
                fout.write(f"AF_ABK {ch_mask} 0 0 0 0 0 1\n")
