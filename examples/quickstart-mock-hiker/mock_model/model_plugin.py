"""Minimal pure-Python serving model plugin demonstrating switchable operator dispatch."""
from __future__ import annotations

from fused import resolve_operator


class AttentionBlock:
    def forward(self, xs, layer_id=0):
        fn = resolve_operator("attn")
        if fn is not None:
            return fn(xs, scale=1.0, layer_id=layer_id)
        offset = (layer_id % 7) * 0.001
        return [x + offset for x in xs]


class MoeBlock:
    def forward(self, xs, layer_id=0):
        fn = resolve_operator("moe")
        if fn is not None:
            return fn(xs, scale=1.0, layer_id=layer_id)
        offset = (layer_id % 7) * 0.001
        return [x + offset for x in xs]


class DenseFfnBlock:
    def forward(self, xs, layer_id=0):
        offset = (layer_id % 7) * 0.001
        return [x + offset for x in xs]


class DecoderLayer:
    def __init__(self, layer_id=0):
        self.layer_id = layer_id
        self.attn = AttentionBlock()
        self.moe = MoeBlock()
        self.ffn = DenseFfnBlock()

    def forward(self, xs):
        fn = resolve_operator("layer")
        if fn is not None:
            return fn(xs, scale=1.0, layer_id=self.layer_id)
        h = self.attn.forward(xs, layer_id=self.layer_id)
        return self.moe.forward(h, layer_id=self.layer_id)
