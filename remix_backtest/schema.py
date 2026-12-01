"""Pydantic models for the strategy document and shared enums.

The strategy document is described in docs/strategy-format.md.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_serializer

SCHEMA_VERSION = "0.1"


class DataType(str, Enum):
    PANEL = "panel"      # float frame: dates x tickers
    MASK = "mask"        # bool frame:  dates x tickers
    WEIGHTS = "weights"  # float frame: target weights, rows sum <= 1
    SERIES = "series"    # float series indexed by date
    SCALAR = "scalar"    # single number
    ORDERS = "orders"    # terminal output of execution.* operators


class Position(BaseModel):
    x: float = 0
    y: float = 0


class Node(BaseModel):
    id: str
    op: str
    label: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    position: Position | None = None

    @field_validator("id")
    @classmethod
    def _id_nonempty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("node id must be non-empty")
        return v


class Edge(BaseModel):
    source: str
    target: str
    input: str


class Lineage(BaseModel):
    parent_id: str | None = None
    parent_version: int | None = None


class Strategy(BaseModel):
    schema_version: str = SCHEMA_VERSION
    id: str
    name: str
    version: int = 1
    author: str | None = None
    lineage: Lineage = Field(default_factory=Lineage)
    description: str | None = None
    # The size of the bars the rules read and trade on: "1d", one bar a day, the default; or "5m",
    # five-minute bars inside the trading day, for strategies that buy and sell during the session.
    bar: Literal["1d", "5m"] = "1d"
    nodes: list[Node]
    edges: list[Edge] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _daily_is_unsaid(self, handler: Any) -> dict[str, Any]:
        """A daily strategy is written exactly as it was before bar sizes existed: `bar` appears only when it is not daily."""
        doc = handler(self)
        if doc.get("bar") == "1d":
            doc.pop("bar")
        return doc

    def node_map(self) -> dict[str, Node]:
        return {n.id: n for n in self.nodes}

    def inputs_of(self, node_id: str) -> dict[str, str]:
        """Map input port name -> source node id for a node."""
        return {e.input: e.source for e in self.edges if e.target == node_id}

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "author": self.author,
            "description": self.description,
        }
