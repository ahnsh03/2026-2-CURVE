"""Bounded state for a serial, single-camera B2 inference worker."""

import sys
from collections import OrderedDict


class ReceiptWindow:
    """Own the vectors until a completed disk write can be acknowledged."""

    limit = 512

    def __init__(self):
        self.vectors = OrderedDict()

    def remember(self, model, key, session):
        # The shared service normally evicts after 64 predictions. Move only
        # the 22 quality values here, with no RGB, masks, or extra GP history.
        token = (session, key)
        self.vectors[token] = model.pending.pop(token)
        self.vectors.move_to_end(token)
        while len(self.vectors) > self.limit:
            self.vectors.popitem(last=False)

    def confirm(self, model, key, session):
        token = (session, key)
        vector = self.vectors.get(token)
        if vector is None:
            return dict(
                recorded_anchor_committed=False,
                reason="unavailable_source",
                GT_labels_observed=False,
                changes_predictive_mean=False,
            )
        model.pending[token] = vector
        try:
            result = model.commit(key, session)
        finally:
            del model.pending[token]
        # Keep the slot so the limit measures elapsed predictions, including
        # those already confirmed. A duplicate receipt cannot be committed.
        self.vectors[token] = None
        return result


class GraphPerception:
    """Replay the fixed B2 forward pass. Outputs live until the next request."""

    def __init__(self, net):
        self.net = net
        self.graph = None
        self.disabled = False

    def _capture(self, tensor, expected):
        import torch

        stream = torch.cuda.Stream(device=tensor.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            buf = tensor.clone()
            for _ in range(3):
                self.net(buf)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = self.net(buf)
        graph.replay()
        if len(output) != 2 or not all(
            torch.equal(a, b) for a, b in zip(output, expected, strict=True)
        ):
            raise RuntimeError("B2 capture changed warm-up logits")
        self.buffer = buf
        self.output = output
        self.graph = graph

    def __call__(self, tensor):
        if self.disabled:
            return self.net(tensor)
        if self.graph is None:
            result = self.net(tensor)
            try:
                self._capture(tensor, result)
            except RuntimeError as error:
                self.disabled = True
                print(f"B2 CUDA Graph disabled ({error})", file=sys.stderr, flush=True)
            else:
                print("B2 CUDA Graph verified", file=sys.stderr, flush=True)
            return result
        if (
            tensor.shape != self.buffer.shape
            or tensor.dtype != self.buffer.dtype
            or tensor.device != self.buffer.device
        ):
            raise ValueError("B2 graph input changed")
        self.buffer.copy_(tensor)
        self.graph.replay()
        return self.output
