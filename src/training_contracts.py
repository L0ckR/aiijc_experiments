"""Sample-weighted gradient accumulation and explicit optimizer-update accounting."""
from dataclasses import dataclass


def microbatch_sizes(rows: int, batch_size: int) -> list[int]:
    if type(rows) is not int or type(batch_size) is not int or rows < 1 or batch_size < 1:
        raise ValueError('Positive integer rows and batch_size required')
    return [min(batch_size, rows-start) for start in range(0,rows,batch_size)]


def accumulation_weight(step: int, sizes: list[int], accumulation: int) -> float:
    """Multiplier for a microbatch MEAN loss, equivalent to window sample mean."""
    if type(accumulation) is not int or accumulation < 1 or not sizes or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError('Positive sample sizes and accumulation required')
    if type(step) is not int or not 0 <= step < len(sizes):
        raise ValueError('Invalid microbatch step')
    start=(step//accumulation)*accumulation
    return sizes[step]/sum(sizes[start:start+accumulation])


@dataclass
class OptimizerUpdateAudit:
    successful: int = 0
    skipped: int = 0

    def record_scaler(self, before: float, after: float) -> None:
        import math
        if not math.isfinite(before) or not math.isfinite(after) or before <= 0 or after <= 0:
            raise FloatingPointError('Invalid GradScaler scale')
        if after < before:
            self.skipped += 1
        else:
            self.successful += 1

    def require_success(self, minimum: int = 1) -> None:
        if type(minimum) is not int or minimum < 1:
            raise ValueError('Positive minimum successful updates required')
        if self.successful < minimum:
            raise RuntimeError(f'Only {self.successful} successful optimizer updates; required {minimum}; skipped {self.skipped}')

    def as_dict(self):
        return {'successful':self.successful,'skipped':self.skipped}
