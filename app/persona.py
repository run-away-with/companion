from collections.abc import Callable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.config import ROOT


PersonaText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PersonaRules = Annotated[tuple[PersonaText, ...], Field(min_length=1)]


class PersonaSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: PersonaText
    role: PersonaText
    style: PersonaRules
    boundaries: PersonaRules


PersonaLoader = Callable[[], PersonaSpec]


def load_persona() -> PersonaSpec:
    return PersonaSpec.model_validate_json((ROOT / "config" / "persona.json").read_text(encoding="utf-8"))
