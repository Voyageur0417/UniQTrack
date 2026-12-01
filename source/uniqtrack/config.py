from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    hidden: int = 256
    heads: int = 8
    kmin: int = 50
    kmax: int = 500
    response_threshold: float = 0.3
    reliability_low: float = 0.2
    reliability_high: float = 0.7
    confidence: float = 0.5
    track_nms: float = 0.9
    det_nms: float = 0.5
    retention: int = 30
    eps: float = 1e-6
    seed: int = 42


CFG = Settings()
