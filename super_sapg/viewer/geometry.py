"""URDF visual geometry and batched, uncollapsed link transforms."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh

from ..tasks.kinematics import FINGERTIP_LINKS, PALM_LINK, URDF
from ..tasks.rotations import axis_angle_to_mat, mat_to_quat

ASSETS = URDF.parent.parent
TABLE_SIZE = tuple(float(value) for value in ET.parse(ASSETS / "table_narrow.urdf")
                   .find("link/visual/geometry/box").get("size").split())


def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return q[..., [3, 0, 1, 2]]


def resolve_mesh(urdf: Path, filename: str) -> Path:
    for directory in (urdf.parent, urdf.parent.parent):
        path = directory / filename
        if path.is_file():
            return path
    raise FileNotFoundError(f"{filename} referenced by {urdf}")


def vector(node: Optional[ET.Element], key: str, default: str) -> torch.Tensor:
    return torch.tensor([float(value) for value in (default if node is None else node.get(key, default)).split()])


def origin(node: Optional[ET.Element]) -> Tuple[torch.Tensor, torch.Tensor]:
    position = vector(node, "xyz", "0 0 0")
    roll, pitch, yaw = axis_angle_to_mat(torch.eye(3), vector(node, "rpy", "0 0 0"))
    return position, yaw @ pitch @ roll


@dataclass
class Joint:
    parent: str
    child: str
    position: torch.Tensor
    rotation: torch.Tensor
    axis: torch.Tensor
    dof: Optional[int]


@dataclass
class Visual:
    link: str
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: Tuple[int, int, int]
    opacity: float = 1.0


def mesh_parts(path: Path) -> List[Tuple[str, trimesh.Trimesh]]:
    scene = trimesh.load(path, force="scene", process=False)
    return [(name, scene.geometry[name]) for name in scene.geometry]


def mesh_color(mesh: trimesh.Trimesh) -> Tuple[int, int, int]:
    material = getattr(mesh.visual, "material", None)
    color = getattr(material, "main_color", (155, 155, 155))
    return tuple(int(value) for value in color[:3])


class RobotGeometry:
    def __init__(self, dof_names: Sequence[str], urdf: Path = URDF):
        self.urdf = urdf
        self.xml = ET.parse(urdf).getroot()
        self.links = tuple(node.get("name") for node in self.xml.findall("link"))
        table = {node.find("child").get("link"): node for node in self.xml.findall("joint")}
        dofs = {name: index for index, name in enumerate(dof_names)}
        self.roots = tuple(link for link in self.links if link not in table)
        self.joints: List[Joint] = []
        visited = set(self.roots)
        pending = dict(table)
        while pending:
            count = len(pending)
            for child, node in tuple(pending.items()):
                parent = node.find("parent").get("link")
                if parent not in visited:
                    continue
                xyz, rotation = origin(node.find("origin"))
                axis = vector(node.find("axis"), "xyz", "1 0 0")
                dof = None if node.get("type") == "fixed" else dofs[node.get("name")]
                self.joints.append(Joint(parent, child, xyz, rotation, axis / axis.norm(), dof))
                visited.add(child)
                del pending[child]
            if len(pending) == count:
                raise ValueError(f"Invalid joint tree in {urdf}")

    def transforms(self, q: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Return per-link (position, rotation), with a leading batch axis."""
        base_pos = q.new_tensor((0.0, 0.8, 0.0)).expand(len(q), 3)
        base_rot = torch.eye(3, dtype=q.dtype, device=q.device).expand(len(q), 3, 3)
        poses = {link: (base_pos, base_rot) for link in self.roots}
        for joint in self.joints:
            pos, rot = poses[joint.parent]
            pos = pos + rot @ joint.position.to(q)
            rot = rot @ joint.rotation.to(q)
            if joint.dof is not None:
                rot = rot @ axis_angle_to_mat(joint.axis.to(q), q[:, joint.dof])
            poses[joint.child] = pos, rot
        return poses

    @staticmethod
    def debug_frames(poses: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        palm, rotation = poses[PALM_LINK]
        palm = palm + rotation @ palm.new_tensor((0.0, -0.02, 0.16))
        tips = []
        for index, name in enumerate(FINGERTIP_LINKS):
            pos, rot = poses[name]
            tips.append(pos + rot @ pos.new_tensor((0.06 if index == 3 else 0.05, 0.005, 0.0)))
        return palm, rotation, torch.stack(tips, dim=1)

    def visuals(self) -> List[Visual]:
        materials = {node.get("name"): node.find("color").get("rgba")
                     for node in self.xml.findall("material") if node.find("color") is not None}
        visuals = []
        cache = {}
        for link in self.xml.findall("link"):
            name = link.get("name")
            for index, node in enumerate(link.findall("visual")):
                mesh_node = node.find("geometry/mesh")
                path = resolve_mesh(self.urdf, mesh_node.get("filename"))
                if path not in cache:
                    cache[path] = mesh_parts(path)
                xyz, rotation = origin(node.find("origin"))
                scale = vector(mesh_node, "scale", "1 1 1").numpy()
                material = node.find("material")
                rgba = None
                if material is not None:
                    local = material.find("color")
                    rgba = local.get("rgba") if local is not None else materials.get(material.get("name"))
                for part, (_, mesh) in enumerate(cache[path]):
                    vertices = (mesh.vertices * scale) @ rotation.numpy().T + xyz.numpy()
                    color, opacity = mesh_color(mesh), 1.0
                    if rgba is not None:
                        r, g, b, opacity = map(float, rgba.split())
                        color = tuple(round(value * 255) for value in (r, g, b))
                    visuals.append(Visual(name, f"{name}/{index}-{part}", vertices, mesh.faces, color, opacity))
        return visuals


def render_quaternions(rotation: torch.Tensor) -> np.ndarray:
    return xyzw_to_wxyz(mat_to_quat(rotation).numpy())
