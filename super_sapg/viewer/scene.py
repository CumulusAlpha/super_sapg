"""Viser scene updates from CPU snapshots of the native simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, radians, sqrt
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import trimesh
import viser

from ..tasks.rotations import quat_to_mat
from .geometry import ASSETS, TABLE_SIZE, RobotGeometry, mesh_color, mesh_parts, render_quaternions, xyzw_to_wxyz

GROUPS = (
    ("arm", "Robot Arm (KUKA)"), ("hand", "Robot Hand (Allegro)"), ("table", "Table"),
    ("object", "Object"), ("goal", "Goal Object"), ("wm_hand", "WM Hand"),
    ("wm_object", "WM Object"), ("grid", "Ground Grid"), ("debug", "Debug Overlays"),
)
DEBUG = (
    ("object_kp", "Object Keypoints"), ("goal_kp", "Goal Keypoints"), ("errors", "Keypoint Error Lines"),
    ("tips", "Fingertips"), ("palm", "Palm Frame"), ("volume", "Target Volume"), ("lift", "Lift Threshold"),
)
CAMERAS = ("Free", "Front", "Side", "Top", "Hand Close-up")
BLUE = (150, 210, 255)
DEFAULT_LOOK = (0.0, 0.30, 0.54)
DEFAULT_POS = (1.76, -1.75, 1.30)
IDENTITY = (1.0, 0.0, 0.0, 0.0)


@dataclass
class SceneOptions:
    selected: int = 0
    hide_others: bool = True
    track: bool = False
    fov: float = 45.0
    camera: str = "Free"
    camera_revision: int = 0
    show_wm: bool = True
    groups: Dict[str, bool] = field(default_factory=lambda: dict.fromkeys(dict(GROUPS), True))
    opacity: Dict[str, float] = field(default_factory=lambda: dict.fromkeys(dict(GROUPS), 1.0))
    debug: Dict[str, bool] = field(default_factory=lambda: dict.fromkeys(dict(DEBUG), True))


@dataclass
class SceneFrame:
    q: np.ndarray
    obj: np.ndarray
    goal: np.ndarray
    table: np.ndarray
    lift_z: np.ndarray
    wm_q: Optional[np.ndarray]
    wm_object: Optional[np.ndarray]  # XYZ and WXYZ.


def box_edges(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    corners = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T
    return np.array([(corners[i], corners[i ^ bit])
                     for i in range(8) for bit in (1, 2, 4) if i & bit == 0])


class ViserScene:
    def __init__(
        self, server: viser.ViserServer, dofs: Sequence[str], spacing: float, sizes: np.ndarray,
        keypoints: np.ndarray, volume: np.ndarray,
    ):
        self.server = server
        scene = server.scene
        self.robot = RobotGeometry(dofs)
        self.sizes = sizes
        self.keypoints = keypoints
        self.volume_edges = box_edges(volume[:, 0], volume[:, 1])
        width = ceil(sqrt(len(sizes)))
        indices = np.arange(len(sizes))
        self.offsets = 2 * spacing * np.column_stack((indices % width, indices // width, np.zeros(len(sizes))))

        scene.set_up_direction("+z")
        self.grid = scene.add_grid("/ground/grid", infinite_grid=True, cell_size=0.1, section_size=0.5,
                                   fade_distance=max(5.0, width * 3 * spacing), plane_opacity=0.12,
                                   plane_color=(135, 143, 153))
        scene.add_light_hemisphere("/lights/fill", intensity=0.45)
        server.initial_camera.position = DEFAULT_POS
        server.initial_camera.look_at = DEFAULT_LOOK
        server.initial_camera.fov = radians(45)
        self.camera_revision = 0
        self.camera_anchor: Optional[np.ndarray] = None
        self.tracking = False
        self.camera_selection = 0
        self.fov = 45.0

        self.robot_meshes = []
        self.wm_meshes = []
        self.groups: Dict[str, list] = {key: [] for key, _ in GROUPS}
        for visual in self.robot.visuals():
            group = "arm" if visual.link.startswith("iiwa7_") else "hand"
            handle = self._mesh(f"/real/robot/{group}/{visual.name}", visual.vertices, visual.faces, visual.color)
            self.robot_meshes.append((visual.link, handle))
            self.groups[group].append((handle, visual.opacity))
            if group == "hand":
                handle = self._mesh(f"/world_model/hand/{visual.name}", visual.vertices, visual.faces, BLUE)
                self.wm_meshes.append((visual.link, handle))
                self.groups["wm_hand"].append((handle, 1.0))
        self.table_mesh = self._solid("/real/table", trimesh.creation.box(TABLE_SIZE), (107, 118, 124))
        self.groups["table"].append((self.table_mesh, 1.0))

        self.cubes = {}
        parts = mesh_parts(ASSETS / "objects/meshes/cube_multicolor.obj")
        for group, path in (("object", "/real/object"), ("goal", "/real/goal")):
            handles = [self._solid(f"{path}/{name}", mesh, mesh_color(mesh)) for name, mesh in parts]
            self.groups[group].extend((handle, 1.0) for handle in handles)
            self.cubes[group] = handles
        self.wm_cube = self._solid("/world_model/object", trimesh.creation.box(), BLUE)
        self.groups["wm_object"].append((self.wm_cube, 1.0))

        sphere = trimesh.creation.icosphere(subdivisions=1, radius=0.009)
        cylinder = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=8)
        self.debug = {
            "object_kp": self._solid("/debug/object_keypoints", sphere, (255, 151, 48)),
            "goal_kp": self._solid("/debug/goal_keypoints", sphere, (98, 235, 152)),
            "tips": self._solid("/debug/fingertips", sphere, (255, 94, 148)),
            "errors": self._solid("/debug/keypoint_errors", cylinder, (253, 196, 85)),
            "palm": self._solid("/debug/palm", cylinder, (255, 255, 255)),
            "volume": self._solid("/debug/target_volume", cylinder, (92, 180, 227)),
            "lift": self._solid("/debug/lift_threshold", trimesh.creation.box((TABLE_SIZE[0], TABLE_SIZE[1], 0.001)),
                                (99, 175, 255)),
        }

    def _mesh(self, name: str, vertices: np.ndarray, faces: np.ndarray, color: Tuple[int, int, int]):
        return self.server.scene.add_batched_meshes_simple(
            name, vertices, faces, batched_wxyzs=np.array([IDENTITY]), batched_positions=np.zeros((1, 3)),
            batched_colors=color, lod="off", cast_shadow=False, receive_shadow=False,
            visible=False,
        )

    def _solid(self, name: str, mesh: trimesh.Trimesh, color: Tuple[int, int, int]):
        return self._mesh(name, mesh.vertices, mesh.faces, color)

    @staticmethod
    def _pose(handle, position: np.ndarray, rotation: Optional[np.ndarray] = None,
              scale: Optional[np.ndarray] = None) -> None:
        handle.batched_positions = np.asarray(position, dtype=np.float32)
        handle.batched_wxyzs = np.asarray(
            np.broadcast_to(IDENTITY, (len(position), 4)) if rotation is None else rotation, dtype=np.float32)
        if scale is not None:
            handle.batched_scales = np.asarray(scale, dtype=np.float32)

    def _link_poses(self, meshes: list, poses: dict, offset: np.ndarray) -> None:
        rotations = {}
        for link, handle in meshes:
            if handle.visible:
                pos, rot = poses[link]
                if link not in rotations:
                    rotations[link] = render_quaternions(rot)
                self._pose(handle, pos.numpy() + offset, rotations[link])

    def _lines(self, name: str, segments: np.ndarray, radius: float) -> None:
        start, end = segments.reshape(-1, 2, 3).transpose(1, 0, 2)
        direction = end - start
        lengths = np.linalg.norm(direction, axis=-1)
        unit = direction / np.maximum(lengths[:, None], 1e-9)
        rotation = np.column_stack((1 + unit[:, 2], -unit[:, 1], unit[:, 0], np.zeros(len(start))))
        norm = np.linalg.norm(rotation, axis=-1)
        opposite = norm < 1e-6
        rotation[opposite] = (0, 1, 0, 0)
        rotation /= np.linalg.norm(rotation, axis=-1, keepdims=True)
        width = np.full(len(start), radius)
        self._pose(self.debug[name], (start + end) * 0.5, rotation, np.column_stack((width, width, lengths)))

    def _overlays(self, frame: SceneFrame, obj: np.ndarray, goal: np.ndarray, table: np.ndarray,
                  ids: np.ndarray, offset: np.ndarray, palm: np.ndarray, palm_rot: np.ndarray, tips: np.ndarray) -> None:
        visible = {name for name, handle in self.debug.items() if handle.visible}
        if visible.intersection(("object_kp", "goal_kp", "errors")):
            points = []
            for name, pose in (("object_kp", obj), ("goal_kp", goal)):
                rotation = quat_to_mat(torch.from_numpy(pose[:, 3:7])).numpy()
                coords = self.keypoints[ids] @ rotation.transpose(0, 2, 1) + (pose[:, :3] + offset)[:, None]
                points.append(coords)
                if name in visible:
                    self._pose(self.debug[name], coords.reshape(-1, 3))
            if "errors" in visible:
                self._lines("errors", np.stack(points, axis=2), 0.0014)
        if "tips" in visible:
            self._pose(self.debug["tips"], (tips + offset[:, None]).reshape(-1, 3))
        if "palm" in visible:
            centers = np.broadcast_to((palm + offset)[:, None], (len(ids), 3, 3))
            self._lines("palm", np.stack((centers, centers + 0.075 * palm_rot.transpose(0, 2, 1)), axis=2), 0.0025)
            self.debug["palm"].batched_colors = np.tile(
                np.array([(241, 76, 72), (90, 215, 126), (82, 157, 255)], dtype=np.uint8), (len(ids), 1))
        if "volume" in visible:
            self._lines("volume", self.volume_edges[None] + offset[:, None, None], 0.0015)
        if "lift" in visible:
            pos = table[:, :3].copy()
            pos[:, 2] = frame.lift_z[ids]
            self._pose(self.debug["lift"], pos + offset)

    def _camera(self, view: SceneOptions, anchor: np.ndarray, offset: np.ndarray) -> None:
        clients = tuple(self.server.get_clients().values())
        if self.fov != view.fov:
            self.fov = view.fov
            self.server.initial_camera.fov = radians(view.fov)
            for client in clients:
                client.camera.fov = radians(view.fov)
        if self.camera_revision != view.camera_revision:
            self.camera_revision = view.camera_revision
            focus = np.asarray(DEFAULT_LOOK) + offset
            if view.camera == "Hand Close-up":
                focus = anchor
            distance = {
                "Free": np.asarray(DEFAULT_POS) - DEFAULT_LOOK,
                "Front": (0.0, -2.15, 0.40), "Side": (2.1, 0.0, 0.45),
                "Top": (0.0, -0.001, 2.4), "Hand Close-up": (0.45, -0.55, 0.30),
            }[view.camera]
            for client in clients:
                client.camera.position = focus + distance
                client.camera.look_at = focus
                client.camera.up_direction = (0, 0, 1)
        elif view.track and self.camera_anchor is not None:
            delta = anchor - self.camera_anchor
            if not self.tracking or self.camera_selection != view.selected:
                # Preserve each client's orbit when switching the tracked environment.
                for client in clients:
                    move = anchor - client.camera.look_at
                    client.camera.position += move
                    client.camera.look_at = anchor
            elif np.linalg.norm(delta) > 1e-6:
                for client in clients:
                    client.camera.position += delta
                    client.camera.look_at += delta
        self.camera_anchor = anchor
        self.camera_selection = view.selected
        self.tracking = view.track

    @torch.no_grad()
    def update(self, frame: SceneFrame, view: SceneOptions) -> None:
        ids = np.array([view.selected]) if view.hide_others else np.arange(len(frame.q))
        offset = np.zeros((1, 3)) if view.hide_others else self.offsets
        selected = 0 if view.hide_others else view.selected
        have_wm = view.show_wm and frame.wm_q is not None
        for group, handles in self.groups.items():
            enabled = view.groups[group] and (have_wm or not group.startswith("wm_"))
            for handle, opacity in handles:
                handle.visible = enabled
                handle.opacity = view.opacity[group] * opacity
        self.grid.visible = view.groups["grid"]
        self.grid.plane_opacity = 0.12 * view.opacity["grid"]
        self.grid.cell_thickness = view.opacity["grid"]
        self.grid.section_thickness = view.opacity["grid"]
        for name, handle in self.debug.items():
            handle.visible = view.groups["debug"] and view.debug[name]
            handle.opacity = view.opacity["debug"] * (0.18 if name == "lift" else 1.0)

        poses = self.robot.transforms(torch.from_numpy(frame.q[ids]))
        self._link_poses(self.robot_meshes, poses, offset)
        obj, goal, table = (value[ids] for value in (frame.obj, frame.goal, frame.table))
        self._pose(self.table_mesh, table[:, :3] + offset, xyzw_to_wxyz(table[:, 3:7]))
        for group, pose in (("object", obj), ("goal", goal)):
            for handle in self.cubes[group]:
                self._pose(handle, pose[:, :3] + offset, xyzw_to_wxyz(pose[:, 3:7]), self.sizes[ids])
        if have_wm:
            if view.groups["wm_hand"]:
                self._link_poses(self.wm_meshes, self.robot.transforms(torch.from_numpy(frame.wm_q[ids])), offset)
            wm_obj = frame.wm_object[ids]
            self._pose(self.wm_cube, wm_obj[:, :3] + offset, wm_obj[:, 3:7], self.sizes[ids])

        palm, rot, tips = (value.numpy() for value in self.robot.debug_frames(poses))
        self._overlays(frame, obj, goal, table, ids, offset, palm, rot, tips)
        anchor = (palm[selected] + obj[selected, :3]) * 0.5 + offset[selected]
        self._camera(view, anchor, offset[selected])
