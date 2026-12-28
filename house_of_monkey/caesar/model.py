"""Immutable data passed from the source adapter to later Cage stages."""
from dataclasses import dataclass

Point = tuple[float, float, float]
Edge = tuple[int, int]


@dataclass(frozen=True)
class Atom:
    global_id: int
    source_id: str
    element: str


@dataclass(frozen=True)
class Channel:
    id: str
    reaction: str
    final_orders_global: str  # Metadata only. Never apply product edits on import.


@dataclass(frozen=True)
class Pose:
    name: str
    rank: int
    nuc: int
    elec: int
    channels: tuple[Channel, ...]
    xyz_A: tuple[Point, ...]
    source: str
    method: str
    distance_A: float
    baboon_offnormal_deg: float
    energy_kJ_mol: float
    reference_structure: str
    relative_kJ_mol: float | None


@dataclass(frozen=True)
class Ensemble:
    source_run: str
    source_medium: str
    atoms: tuple[Atom, ...]
    connectivity: tuple[Edge, ...]
    poses: tuple[Pose, ...]
    input_sha256: dict[str, str]
