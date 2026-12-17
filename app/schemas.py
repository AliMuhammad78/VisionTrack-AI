from pydantic import BaseModel, Field
from typing import Annotated

Coordinate = Annotated[float, Field(ge=0, le=1)]

Point = tuple[Coordinate, Coordinate]
Line = tuple[Point, Point]


class GateSchema(BaseModel):
    line_a: Line
    line_b: Line