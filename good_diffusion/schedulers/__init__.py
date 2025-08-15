import importlib


def build_scheduler(cfg, return_cls=False):
    module, cls = cfg.target.rsplit(".", 1)
    module = importlib.import_module(module)
    scheduler_cls = getattr(module, cls)

    if return_cls:
        return scheduler_cls
    return scheduler_cls(**cfg.params)
