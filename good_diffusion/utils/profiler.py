import torch
import contextlib


class OptionalProfiler:
    def __init__(
        self,
        enable_profiling,
        output_dir,
    ):
        self.enable_profiling = enable_profiling
        self.output_dir = output_dir

    def __enter__(self):
        if self.enable_profiling:
            self.profiler = torch.profiler.profile(
                schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(
                    self.output_dir
                ),
                # on_trace_ready=torch.profiler.tensorboard_trace_handler(self.cfg.train.output_dir),
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
                with_flops=True,
            )
            self.profiler.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.enable_profiling:
            self.profiler.__exit__(exc_type, exc_value, traceback)

    def step(self):
        if self.enable_profiling:
            self.profiler.step()

    def stop(self):
        if self.enable_profiling:
            self.profiler.stop()
