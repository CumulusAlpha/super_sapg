"""CUDA graph replay and sampled phase timing for the WM runner."""

import time
from typing import Dict

import torch
from torch.utils._pytree import tree_map


class CudaUpdateGraph:
    """Replay a fixed-shape update using private input and output storage."""

    def __init__(self, update, device: torch.device):
        self.update = update
        self.stream = torch.cuda.Stream(device=device)
        self.inputs = None
        self.outputs = None
        self.graph = None
        self.warmup_steps = 3

    def __call__(self, *inputs):
        if self.inputs is None:
            self.inputs = tree_map(lambda value: value.detach().clone(), inputs)
        else:
            tree_map(self._copy_input, self.inputs, inputs)

        if self.warmup_steps:
            # Warm up compilation and optimizer state with real training updates.
            caller = torch.cuda.current_stream(self.stream.device)
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                result = self.update(*self.inputs)
            caller.wait_stream(self.stream)
            self.warmup_steps -= 1
            return result

        if self.graph is None:
            with torch.cuda.device(self.stream.device):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.stream):
                    self.outputs = self.update(*self.inputs)
                self.graph = graph
        # Capture records work. Replay executes the update for this batch.
        self.graph.replay()
        return {name: value.clone() for name, value in self.outputs.items()}

    @staticmethod
    @torch.no_grad()
    def _copy_input(target: torch.Tensor, source: torch.Tensor) -> None:
        if (target.shape, target.dtype, target.device) != (source.shape, source.dtype, source.device):
            raise ValueError("CUDA graph input shape, dtype, or device changed")
        target.copy_(source)


class PhaseTimings:
    """Sample a training iteration with one CUDA wait for all phase boundaries."""

    def __init__(self, device: torch.device):
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self.boundaries = []
        self.mark("")

    def mark(self, phase: str) -> None:
        if self.stream is None:
            boundary = time.perf_counter()
        else:
            boundary = self.stream.record_event(torch.cuda.Event(enable_timing=True))
        self.boundaries.append((phase, boundary))

    def stats(self) -> Dict[str, float]:
        if self.stream is not None:
            self.boundaries[-1][1].synchronize()
        return {
            f"profile/ms/{phase}": (
                start.elapsed_time(end) if self.stream is not None else 1000 * (end - start)
            )
            for (_, start), (phase, end) in zip(self.boundaries, self.boundaries[1:])
        }
