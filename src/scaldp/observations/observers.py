"""Scope: Explicit synchronous diagnostic observers, composed by actors and adapters.
Non-goals: No logging, method replacement or simulator configuration.
Shapes: Call-site-defined event arguments; emitted tensors are borrowed read-only.
Dtype/device: Observers receive existing tensors without conversion.
RNG: No draws; observers must not change caller RNG.
Gradients: Observers must not mutate borrowed values or retain learner graphs.
State identity: Ordinary Python callbacks, absent from state_dict/checkpoints.
Configuration: Context-managed observers only; callback errors propagate.
"""

from contextlib import contextmanager


class Observers:
    def __init__(self):
        self.callbacks = []

    @contextmanager
    def observe(self, callback):
        self.callbacks.append(callback)
        try:
            yield
        finally:
            self.callbacks.remove(callback)

    def emit(self, *args):
        for callback in tuple(self.callbacks):
            callback(*args)


__all__ = ["Observers"]
