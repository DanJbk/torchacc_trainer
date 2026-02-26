from abc import ABC, abstractmethod
from typing import Any


class StatefulComponent(ABC):
    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        pass

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass
