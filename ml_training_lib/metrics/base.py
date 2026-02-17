from dataclasses import dataclass


@dataclass
class RunningMetric:
    total: float = 0.0
    count: int = 0
    last: float = 0.0

    def update(self, value: float, n: int = 1) -> None:
        self.last = float(value)
        self.total += float(value) * n
        self.count += n

    @property
    def average(self) -> float:
        return self.total / self.count if self.count else 0.0


class SimpleMetricLogger:
    def __init__(self) -> None:
        self._metrics: dict[str, RunningMetric] = {}

    def reset(self) -> None:
        self._metrics = {}

    def update(self, name: str, value: float, n: int = 1) -> None:
        if name not in self._metrics:
            self._metrics[name] = RunningMetric()
        self._metrics[name].update(value=value, n=n)

    def average(self, name: str) -> float:
        metric = self._metrics.get(name)
        if not metric:
            return 0.0
        return metric.average

    def last(self, name: str) -> float:
        metric = self._metrics.get(name)
        if not metric:
            return 0.0
        return metric.last

    def snapshot(self) -> dict[str, float]:
        return {name: metric.average for name, metric in self._metrics.items()}
