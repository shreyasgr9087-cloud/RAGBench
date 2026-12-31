"""Trusted runtime probes. Predictions are JSON data, never Python source."""
import json
from types import SimpleNamespace
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


def optional():
    class Model(BaseModel):
        name: Optional[str]
    return Model()


def attributes():
    class Model(BaseModel):
        model_config = ConfigDict(from_attributes=True)
        x: int
    return Model.model_validate(SimpleNamespace(x=7)).x


def extra():
    class Model(BaseModel):
        model_config = ConfigDict(extra="forbid")
        x: int
    return Model(x=1, y=2)


def strict():
    class Model(BaseModel):
        x: int
    return Model.model_validate({"x": "123"}, strict=True)


def dump():
    class Model(BaseModel):
        x: int
    return Model(x=7).model_dump()


def before():
    class Model(BaseModel):
        numbers: list[int]

        @field_validator("numbers", mode="before")
        @classmethod
        def wrap(cls, value):
            return [value]
    return Model(numbers="2").numbers


def pattern():
    class Model(BaseModel):
        code: str = Field(pattern="^A")
    return Model(code="B")


def frozen():
    class Model(BaseModel):
        model_config = ConfigDict(frozen=True)
        x: int
    instance = Model(x=1)
    instance.x = 2
    return instance.x


FIXTURES = {fn.__name__: fn for fn in
            (optional, attributes, extra, strict, dump, before, pattern, frozen)}


def observe(fixture_id):
    try:
        return FIXTURES[fixture_id]()
    except ValidationError as exc:
        return exc.errors()[0]["type"]


def verify(fixture_id, prediction):
    actual = observe(fixture_id)
    return {"actual": actual, "prediction": prediction,
            "passed": json.dumps(actual, sort_keys=True) == json.dumps(prediction, sort_keys=True)}
