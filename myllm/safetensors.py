"""Read and write the safetensors format without the safetensors package.

Layout: 8 bytes little-endian header length N, N bytes of JSON {name: {"dtype", "shape", "data_offsets": [a, b]},
"__metadata__": {str: str}}, then the raw little-endian tensor bytes. The C, Rust and JavaScript versions of MyLLM
read and write the same files, and so will the stage 13 export.
"""
import json
import struct

import numpy as np

DTYPES = {"F32": np.float32, "I32": np.int32, "I64": np.int64, "U16": np.uint16, "F64": np.float64}
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}


def save_file(tensors, path, metadata=None):
    """tensors: {name: numpy array or torch tensor}. metadata: {str: str}."""
    header, chunks, offset = {}, [], 0
    for name, t in tensors.items():
        a = t.detach().cpu().contiguous().numpy() if hasattr(t, "detach") else np.ascontiguousarray(t)
        if a.dtype not in NAMES:
            raise ValueError(f"{name}: unsupported dtype {a.dtype}")
        raw = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {"dtype": NAMES[a.dtype], "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)  # align the data to 8 bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for raw in chunks:
            f.write(raw)


def load_file(path):
    """Returns ({name: numpy array}, metadata)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    meta = header.pop("__metadata__", {})
    out = {}
    for name, h in header.items():
        a, b = h["data_offsets"]
        out[name] = np.frombuffer(data[a:b], dtype=np.dtype(DTYPES[h["dtype"]]).newbyteorder("<")).reshape(h["shape"])
    return out, meta
