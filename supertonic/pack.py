"""Make Detour's copy of Supertonic 3 from the makers' files: pack.py <source dir> <output dir>

Supertonic 3 by Supertone, https://huggingface.co/Supertone/supertonic-3, BigScience Open RAIL-M (LICENSE.txt).
CHANGED BY DETOUR: the weights are rounded to 8 bits per channel (398 MB becomes 102), and the four
networks are joined into one file. Nothing is retrained. The config holds where each network starts,
the character table and the ten voices.

Needs onnx==1.24.0 and numpy; the workflow checks the result against pinned SHA-256 values.
"""
import base64
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PARTS = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]
VOICES = ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"]


def rounded(path):
    """The network with every large float table stored as int8 plus a scale per channel."""
    model = onnx.load(path)
    graph = model.graph
    used_by = {name: node.op_type for node in graph.node for name in node.input}
    tables, unpack = [], []
    for table in graph.initializer:
        values = numpy_helper.to_array(table)
        if values.dtype != np.float32 or values.size < 4096:
            tables.append(table)
            continue
        axis = 0 if used_by.get(table.name) in ("Conv", "Gather") else values.ndim - 1
        others = tuple(i for i in range(values.ndim) if i != axis)
        scale = np.maximum(np.abs(values).max(others) / 127, 1e-9).astype(np.float32)
        shape = [1] * values.ndim
        shape[axis] = -1
        small = np.clip(np.round(values / scale.reshape(shape)), -127, 127).astype(np.int8)
        tables += [numpy_helper.from_array(small, table.name + "_q"), numpy_helper.from_array(scale, table.name + "_s")]
        unpack.append(helper.make_node("DequantizeLinear", [table.name + "_q", table.name + "_s"], [table.name], axis=axis))
    nodes = list(graph.node)
    del graph.initializer[:]
    graph.initializer.extend(tables)
    del graph.node[:]
    graph.node.extend(unpack + nodes)
    model.doc_string = "Supertonic 3 by Supertone, changed by Detour: weights rounded to 8 bits. BigScience Open RAIL-M."
    return model.SerializeToString(deterministic=True)


def table(style):
    data = np.array(style["data"], dtype="<f4").reshape(-1)
    return style["dims"], base64.b64encode(data.tobytes()).decode()


def main(source, out):
    parts, start = {}, 0
    with open(f"{out}/supertonic-3-int8.bin", "wb") as pack:
        for name in PARTS:
            network = rounded(f"{source}/onnx/{name}.onnx")
            pack.write(network)
            parts[name] = [start, len(network)]
            start += len(network)
    settings = json.load(open(f"{source}/onnx/tts.json"))
    voices = []
    for name in VOICES:
        style = json.load(open(f"{source}/voice_styles/{name}.json"))
        text_shape, text = table(style["style_ttl"])
        pace_shape, pace = table(style["style_dp"])
        voices.append(dict(name=name, textShape=text_shape, text=text, paceShape=pace_shape, pace=pace))
    chunk = settings["ttl"]["chunk_compress_factor"]
    config = dict(
        engine="supertonic",
        source="Supertonic 3 by Supertone, https://huggingface.co/Supertone/supertonic-3",
        license="BigScience Open RAIL-M, see supertonic-3-LICENSE.txt",
        changes="Weights rounded to 8 bits and the four networks joined into one file by Detour.",
        sampleRate=settings["ae"]["sample_rate"],
        samplesPerFrame=settings["ae"]["base_chunk_size"] * chunk,
        latentSize=settings["ttl"]["latent_dim"] * chunk,
        steps=8,
        speed=1.05,
        parts=parts,
        indexer=json.load(open(f"{source}/onnx/unicode_indexer.json")),
        voices=voices,
    )
    with open(f"{out}/supertonic-3-int8.json", "w", newline="\n") as f:
        json.dump(config, f, separators=(",", ":"))


main(*sys.argv[1:])
