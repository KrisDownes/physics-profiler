"""Self-contained MuJoCo MJCF (.xml) writer with explicit inertial and contact attributes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import xml.etree.ElementTree as ET

GeomType = Literal["box", "sphere", "cylinder"]
FrictionCone = Literal["pyramidal", "elliptic"]


@dataclass(frozen=True)
class MJCFBodySpec:
    """Complete physical specification for exporting a calibrated MuJoCo rigid body."""

    name: str
    geom_type: GeomType
    size: tuple[float, ...]
    mass: float
    diaginertia: tuple[float, float, float]
    inertial_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    friction: tuple[float, float, float] = (0.4, 0.005, 0.0001)
    solref: tuple[float, float] = (0.004, 1.0)
    solimp: tuple[float, float, float] = (0.95, 0.99, 0.001)
    condim: int = 3
    cone: FrictionCone = "pyramidal"
    density: float = 0.0
    viscosity: float = 0.0
    initial_pos: tuple[float, float, float] = (0.0, 0.0, 0.5)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    timestep: float = 0.001
    rgba: tuple[float, float, float, float] = (0.8, 0.3, 0.2, 1.0)

    def __post_init__(self) -> None:
        if self.mass <= 0.0:
            raise ValueError("mass must be strictly positive")
        if any(i <= 0.0 for i in self.diaginertia):
            raise ValueError("diaginertia components must be strictly positive")
        if any(s <= 0.0 for s in self.size):
            raise ValueError("geom size components must be strictly positive")
        if self.timestep <= 0.0:
            raise ValueError("timestep must be strictly positive")
        if self.condim not in (1, 3, 4, 6):
            raise ValueError(f"condim must be one of (1, 3, 4, 6), got {self.condim}")
        if self.density < 0.0 or self.viscosity < 0.0:
            raise ValueError("density and viscosity must be non-negative")
        expected_len = {"sphere": 1, "cylinder": 2, "box": 3}[self.geom_type]
        if len(self.size) != expected_len:
            raise ValueError(
                f"geom_type='{self.geom_type}' requires {expected_len} size values, got {len(self.size)}"
            )


def _fmt_vec(values: tuple[float, ...]) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def write_mjcf(
    spec: MJCFBodySpec,
    output_path: str | Path | None = None,
    *,
    include_ground: bool = True,
) -> str:
    """Generate a self-contained MJCF XML string with explicit inertial and contact tags.

    If ``output_path`` is provided, writes the XML file to disk as UTF-8.
    """
    root = ET.Element("mujoco", {"model": spec.name})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    opt_attrs: dict[str, str] = {
        "timestep": f"{spec.timestep:.6g}",
        "gravity": _fmt_vec(spec.gravity),
        "integrator": "implicitfast",
    }
    if spec.cone != "pyramidal":
        opt_attrs["cone"] = spec.cone
    if spec.density > 0.0:
        opt_attrs["density"] = f"{spec.density:.6g}"
    if spec.viscosity > 0.0:
        opt_attrs["viscosity"] = f"{spec.viscosity:.6g}"
    ET.SubElement(root, "option", opt_attrs)

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "0 0 3", "dir": "0 0 -1", "directional": "true"},
    )

    if include_ground:
        ground_attrs: dict[str, str] = {
            "name": "ground",
            "type": "plane",
            "size": "5 5 0.1",
            "friction": _fmt_vec(spec.friction),
            "solref": _fmt_vec(spec.solref),
            "solimp": _fmt_vec(spec.solimp),
            "rgba": "0.85 0.85 0.85 1",
        }
        if spec.condim != 3:
            ground_attrs["condim"] = str(spec.condim)
        ET.SubElement(worldbody, "geom", ground_attrs)

    body = ET.SubElement(
        worldbody,
        "body",
        {"name": spec.name, "pos": _fmt_vec(spec.initial_pos)},
    )
    ET.SubElement(body, "freejoint", {"name": f"{spec.name}_free"})
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": _fmt_vec(spec.inertial_pos),
            "mass": f"{spec.mass:.6g}",
            "diaginertia": _fmt_vec(spec.diaginertia),
        },
    )
    geom_attrs: dict[str, str] = {
        "name": f"{spec.name}_geom",
        "type": spec.geom_type,
        "size": _fmt_vec(spec.size),
        "friction": _fmt_vec(spec.friction),
        "solref": _fmt_vec(spec.solref),
        "solimp": _fmt_vec(spec.solimp),
        "rgba": _fmt_vec(spec.rgba),
    }
    if spec.condim != 3:
        geom_attrs["condim"] = str(spec.condim)
    ET.SubElement(body, "geom", geom_attrs)

    ET.indent(root, space="  ")
    xml_text = ET.tostring(root, encoding="unicode") + "\n"

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(xml_text, encoding="utf-8")

    return xml_text
