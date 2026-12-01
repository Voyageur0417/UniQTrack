import time
from contextlib import contextmanager
import numpy as np
import torch


@contextmanager
def synchronized_timer(device, record, name):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        yield
    finally:
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        record[name] = (time.perf_counter()-start)*1000


def summarize_ms(latencies):
    if not latencies or min(latencies) <= 0:
        raise ValueError('Need positive measured frame latencies')
    return {'mean_ms': float(np.mean(latencies)), 'p95_ms': float(np.quantile(latencies, .95)),
            'fps': len(latencies)*1000/sum(latencies)}
