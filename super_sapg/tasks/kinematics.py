"""Differentiable forward kinematics from the native AllegroKuka URDF."""

from pathlib import Path
import xml.etree.ElementTree as ET

import torch

from .rotations import axis_angle_to_mat, mm, mv

URDF = (Path(__file__).resolve().parents[2] / "assets/urdf/kuka_allegro_description"
        / "kuka_allegro_touch_sensor.urdf")
PALM_LINK = "iiwa7_link_7"
FINGERTIP_LINKS = ("index_link_3", "middle_link_3", "ring_link_3", "thumb_link_3")


class AllegroKukaFK:
    def __init__(self, dof_names, palm_com, device):
        # Read joint frames directly so mesh loading and inertia parsing stay in IsaacGym.
        joints = ET.parse(URDF).getroot().findall("joint")
        by_child = {joint.find("child").get("link"): joint for joint in joints}
        dofs = {name: index for index, name in enumerate(dof_names)}

        def vector(text):
            return torch.tensor([float(value) for value in text.split()], device=device)

        def chain(link, stop=None):
            path = []
            while link in by_child and link != stop:
                joint = by_child[link]
                origin = joint.find("origin")
                position = vector(origin.get("xyz", "0 0 0"))
                roll, pitch, yaw = vector(origin.get("rpy", "0 0 0"))
                rotations = axis_angle_to_mat(torch.eye(3, device=device), torch.stack((roll, pitch, yaw)))
                rx, ry, rz = rotations.unbind(0)
                rotation = mm(mm(rz, ry), rx)
                axis_node = joint.find("axis")
                axis = vector(axis_node.get("xyz")) if axis_node is not None else None
                path.append((position, rotation, axis, dofs.get(joint.get("name"))))
                link = joint.find("parent").get("link")
            return path[::-1]

        self.arm = chain(PALM_LINK)
        paths = [chain(link, stop=PALM_LINK) for link in FINGERTIP_LINKS]
        self.mount = paths[0][:-4]
        self.fingers = []
        for joints_at_depth in zip(*(path[-4:] for path in paths)):
            positions, rotations, axes, indices = zip(*joints_at_depth)
            self.fingers.append((torch.stack(positions), torch.stack(rotations), torch.stack(axes), list(indices)))
        self.base_pos = vector("0 0.8 0")
        self.base_rot = torch.eye(3, device=device)
        self.palm_offset = vector("0 -0.02 0.16")
        self.palm_com = torch.as_tensor(palm_com, device=device, dtype=torch.float32)
        self.tip_offsets = torch.stack([vector("0.05 0.005 0")] * 3 + [vector("0.06 0.005 0")])

    def forward(self, q, qd):
        pos, rot = self.base_pos.expand(q.shape[0], 3), self.base_rot.expand(q.shape[0], 3, 3)
        linvel, angvel = torch.zeros_like(pos), torch.zeros_like(pos)
        for offset, frame, axis, index in self.arm:
            displacement = mv(rot, offset)
            pos = pos + displacement
            linvel = linvel + torch.cross(angvel, displacement, dim=-1)
            rot = mm(rot, frame)
            if index is not None:
                angvel = angvel + mv(rot, axis) * qd[:, index:index + 1]
                rot = mm(rot, axis_angle_to_mat(axis, q[:, index]))

        palm_pos = pos + mv(rot, self.palm_offset)
        palm_rot = rot
        # PhysX reports velocity at the mass center of the collapsed palm link.
        palm_linvel = linvel + torch.cross(angvel, mv(rot, self.palm_com), dim=-1)
        for offset, frame, _, _ in self.mount:
            pos = pos + mv(rot, offset)
            rot = mm(rot, frame)
        pos, rot = pos[:, None], rot[:, None]
        for offset, frame, axis, indices in self.fingers:
            pos = pos + mv(rot, offset)
            rot = mm(mm(rot, frame), axis_angle_to_mat(axis, q[:, indices]))
        tips = pos + mv(rot, self.tip_offsets)
        return palm_pos, palm_rot, palm_linvel, angvel, tips
