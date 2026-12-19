from typing import Protocol

from app.contracts import ModelRequest, ModelResult


class ModelProvider(Protocol):
    def generate(self, request: ModelRequest) -> ModelResult: ...
