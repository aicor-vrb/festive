"""
The festive table of the group's New Year card, where the PR2 serves itself a drink and
brings it to the camera looking at the table.

The table, its decoration and the camera come from the cramera scene the card was first
recorded in, copied into the git-ignored ``resources`` folder next to this file.
"""

from __future__ import annotations

import json
import math
from abc import ABC
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from scipy.spatial.transform import Rotation
from typing_extensions import Any, Self

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor, PlanExecutor
from coraplex.plans.plan_transformation import PlanTransformation
from coraplex.robot_plans.actions.core.navigation import (
    DrivesBase,
    LookAtAction,
    NavigateAction,
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
)
from coraplex.robot_plans.robot_specific_plan_transformations import (
    DriveWithTheDifferentialDrive,
)
from cramph.context import ContextExtension
from cramph.executor import Pacer, RealTimePacer
from cramph.node import StatechartNode
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Decor,
    Floor,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

# %% the files of the cramera scene


class SceneFile(PathEnumeration):
    """
    The files copied from the cramera scene bundle.
    """

    RESOURCES = Path(__file__).parent / "resources"
    """
    The folder the bundle's files were copied into; mesh paths are relative to it.
    """

    ENVIRONMENT = RESOURCES / "environment.urdf"
    """
    The table, the terrace and Bremen behind them.
    """

    SCENE = RESOURCES / "scene.json"
    """
    The scene description, listing the objects on the table and the camera.
    """

    TRAJECTORY = RESOURCES / "trajectory.json"
    """
    The card's recording, holding the poses of the fireworks at each frame.
    """

    LIGHTING = RESOURCES / "lighting.json"
    """
    The sun and sky the scene description's rendering settings name.
    """

    FIREWORK_MESHES = RESOURCES / "meshes" / "objects" / "fireworks"
    """
    The meshes of the fireworks' rockets and stars.
    """


class SceneKey(StrEnum):
    """
    The keys of the scene bundle's documents read or written here.
    """

    OBJECTS = "objects"
    """
    The objects of the scene description, and in the trajectory the poses of the
    objects at each frame.
    """

    CAMERA = "camera"
    IDENTIFIER = "id"
    START = "spawn"
    MESH = "mesh"
    COLOR = "color"
    POSITION = "position"
    TARGET = "target"
    RENDERING = "rendering"
    ENVIRONMENT_NAME = "environmentName"
    TASK = "task"
    TRAJECTORY_KEY = "key"
    """
    The name an object's poses are stored under in the trajectory.
    """

    FRAME_TIMES = "at"
    """
    The time each frame of the trajectory was recorded at, in seconds.
    """


class SceneObjectName(StrEnum):
    """
    The identifiers of the scene's objects the plans act on.
    """

    TEAPOT = "teapot_/teapot"
    """
    The teapot on its warmer.
    """

    TEA_CUP = "cup_/cup"
    """
    The cup the tea is poured into.
    """

    PUNCH_CUP = "CupRed_6"
    """
    The red cup next to the Feuerzangenbowle, which the punch is ladled into.
    """

    FIREWORK = "Firework"
    """
    The start of the identifiers of the fireworks, which cramera animates after
    recording; they wait below the ground until then.
    """


# %% what the scene description holds


@dataclass(kw_only=True)
class ScenePose:
    """
    A pose in the frame of the world's root, as the scene description writes it.
    """

    x: float
    """
    Position along the table, in meters.
    """

    y: float
    """
    Position across the table, positive toward the robot's side, in meters.
    """

    z: float = 0.0
    """
    Height above the floor, in meters.
    """

    quaternion_x: float = 0.0
    """
    The x part of the orientation quaternion.
    """

    quaternion_y: float = 0.0
    """
    The y part of the orientation quaternion.
    """

    quaternion_z: float = 0.0
    """
    The z part of the orientation quaternion.
    """

    quaternion_w: float = 1.0
    """
    The scalar part of the orientation quaternion.
    """

    @classmethod
    def from_json(cls, *, data: list[float]) -> Self:
        """
        :param data: Position followed by the quaternion in x, y, z, w order.
        """
        x, y, z, quaternion_x, quaternion_y, quaternion_z, quaternion_w = data
        return cls(
            x=x,
            y=y,
            z=z,
            quaternion_x=quaternion_x,
            quaternion_y=quaternion_y,
            quaternion_z=quaternion_z,
            quaternion_w=quaternion_w,
        )

    @classmethod
    def from_point(cls, *, data: list[float]) -> Self:
        """
        :param data: A position, as x, y and z.
        :return: The upright pose at that position.
        """
        x, y, z = data
        return cls(x=x, y=y, z=z)

    @classmethod
    def from_xyz_rpy(
        cls,
        *,
        x: float,
        y: float,
        z: float = 0.0,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
    ) -> Self:
        """
        :param roll: Rotation about the pose's own x-axis, in radians.
        :param pitch: Rotation about the pose's own y-axis, in radians.
        :param yaw: Rotation about the vertical, in radians.
        :return: The pose at the position, turned by roll, pitch and yaw in that order.
        """
        quaternion_x, quaternion_y, quaternion_z, quaternion_w = Rotation.from_euler(
            "xyz", [roll, pitch, yaw]
        ).as_quat()
        return cls(
            x=x,
            y=y,
            z=z,
            quaternion_x=quaternion_x,
            quaternion_y=quaternion_y,
            quaternion_z=quaternion_z,
            quaternion_w=quaternion_w,
        )

    @property
    def yaw(self) -> float:
        """
        Rotation about the vertical, in radians, of an upright pose.
        """
        return 2 * math.atan2(self.quaternion_z, self.quaternion_w)

    def moved_forward(self, *, distance: float) -> ScenePose:
        """
        :param distance: How far to move, in meters; negative moves backward.
        :return: This upright pose moved horizontally along the way it faces.
        """
        return ScenePose.from_xyz_rpy(
            x=self.x + distance * math.cos(self.yaw),
            y=self.y + distance * math.sin(self.yaw),
            z=self.z,
            yaw=self.yaw,
        )

    def to_transform(
        self, *, world: World | None = None
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :param world: The world whose root frame the transform is expressed in; without
            one, the transform has no reference frame.
        """
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=self.x,
            pos_y=self.y,
            pos_z=self.z,
            quat_x=self.quaternion_x,
            quat_y=self.quaternion_y,
            quat_z=self.quaternion_z,
            quat_w=self.quaternion_w,
            reference_frame=None if world is None else world.root,
        )

    def to_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :param world: The world whose root frame the pose is expressed in.
        """
        return Pose3Dimensional.from_xyz_quaternion(
            pos_x=self.x,
            pos_y=self.y,
            pos_z=self.z,
            quat_x=self.quaternion_x,
            quat_y=self.quaternion_y,
            quat_z=self.quaternion_z,
            quat_w=self.quaternion_w,
            reference_frame=world.root,
        )

    def to_planar_pose(self, *, world: World) -> Pose2Dimensional:
        """
        :param world: The world whose root frame the pose is expressed in.
        :return: The pose on the floor below this one, keeping its heading.
        """
        return Pose2Dimensional.from_xy_yaw(
            x=self.x, y=self.y, yaw=self.yaw, reference_frame=world.root
        )


@dataclass(kw_only=True)
class SceneObject:
    """
    An object standing on the festive table.
    """

    identifier: str
    """
    The object's identifier in the scene description.
    """

    start: ScenePose
    """
    Where the object stands before the plan begins.
    """

    mesh: Path
    """
    The mesh the object is shaped by.
    """

    color: Color
    """
    The color of a mesh that brings none of its own.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any], resources: Path) -> Self:
        """
        :param data: One entry of the scene description's objects.
        :param resources: The folder the object's mesh path is relative to.
        """
        return cls(
            identifier=data[SceneKey.IDENTIFIER],
            start=ScenePose.from_json(data=data[SceneKey.START]),
            mesh=resources / data[SceneKey.MESH],
            color=Color.from_hexadecimal(hexadecimal_color=data[SceneKey.COLOR]),
        )

    @property
    def body_name(self) -> str:
        """
        The name of the object's body: its identifier without the model's prefix.
        """
        return self.identifier.split("/")[-1]

    def spawn(
        self, *, world: World, semantic_annotation_type: type[IsGraspable | Decor]
    ) -> None:
        """
        Put the object where it starts, annotated as `semantic_annotation_type`.

        :param world: The world to spawn into.
        :param semantic_annotation_type: What the object is.
        """
        SemanticAnnotationWithRootSpecification(
            name=self.body_name,
            semantic_annotation_type=semantic_annotation_type,
            root_specification=BodySpecification.mesh(
                name=self.body_name, filename=str(self.mesh), color=self.color
            ),
        ).spawn(world=world, parent_T_self=self.start.to_transform())


@dataclass(kw_only=True)
class SceneCamera:
    """
    The camera the card is seen through.
    """

    position: ScenePose
    """
    Where the camera is.
    """

    target: ScenePose
    """
    A point the camera looks at.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: The scene description's camera.
        """
        return cls(
            position=ScenePose.from_point(data=data[SceneKey.POSITION]),
            target=ScenePose.from_point(data=data[SceneKey.TARGET]),
        )

    def pose_in_front(self, *, distance: float, drop: float, yaw: float) -> ScenePose:
        """
        :param distance: How far in front of the camera, horizontally, in meters.
        :param drop: How far below the camera's height, in meters.
        :param yaw: Rotation of the pose about the vertical, in radians.
        :return: The upright pose that far ahead along the camera's horizontal view
            direction.
        """
        heading = math.atan2(
            self.target.y - self.position.y, self.target.x - self.position.x
        )
        return ScenePose.from_xyz_rpy(
            x=self.position.x + distance * math.cos(heading),
            y=self.position.y + distance * math.sin(heading),
            z=self.position.z - drop,
            yaw=yaw,
        )


@dataclass(kw_only=True)
class FestiveScene:
    """
    The objects on the festive table and the camera looking at it.
    """

    objects: list[SceneObject]
    """
    The objects on the table, without the fireworks.
    """

    camera: SceneCamera
    """
    The camera the card is seen through.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any], resources: Path) -> Self:
        """
        :param data: The scene description.
        :param resources: The folder the meshes' paths are relative to.
        """
        return cls(
            objects=[
                SceneObject.from_json(data=entry, resources=resources)
                for entry in data[SceneKey.OBJECTS]
                if not entry[SceneKey.IDENTIFIER].startswith(SceneObjectName.FIREWORK)
            ],
            camera=SceneCamera.from_json(data=data[SceneKey.CAMERA]),
        )

    @classmethod
    def from_file(cls, *, path: Path = SceneFile.SCENE) -> Self:
        """
        :param path: The scene description; its folder holds the meshes.
        """
        return cls.from_json(data=json.loads(path.read_text()), resources=path.parent)

    def object_named(self, *, identifier: SceneObjectName) -> SceneObject:
        """
        :return: The object of that identifier.
        """
        return next(
            scene_object
            for scene_object in self.objects
            if scene_object.identifier == identifier
        )


# %% how the PR2 moves


@dataclass(kw_only=True)
class RealTimeKinematicallySimulatedPlanExecutor(KinematicallySimulatedPlanExecutor):
    """
    Differs from :class:`KinematicallySimulatedPlanExecutor` in ticking at the pace of
    real time, so a recording of the run plays at the robot's own speed.
    """

    pacer: Pacer = field(default_factory=RealTimePacer, kw_only=True)


@dataclass(kw_only=True)
class DriveForwardAlongPlannedPaths(DriveWithTheDifferentialDrive):
    """
    Differs from :class:`DriveWithTheDifferentialDrive` in applying to every planned
    path, whatever the drive: the base turns towards each waypoint, drives forward to it
    and turns again, instead of sliding sideways while it turns.
    """

    def is_applicable(self, *, plan_node: DrivesBase) -> bool:
        return isinstance(plan_node, PathPlanningNavigateAction)


# %% the demonstrations at the table


@dataclass(kw_only=True)
class FestiveTableDemonstration(RobotDemonstration, ABC):
    """
    The PR2 at the festive table, which serves itself a drink and brings the cup to the
    camera.
    """

    used_robot: type[PR2] = PR2

    executor_type: type[PlanExecutor] = RealTimeKinematicallySimulatedPlanExecutor

    ros_node_name: str = "festive_table_demo_node"

    event_segmentation: bool = False
    """
    Differs from :attr:`RobotDemonstration.event_segmentation` in being off, since the
    run is only recorded to be watched.
    """

    plan_adaptations: list[PlanTransformation] | None = field(
        default_factory=lambda: [DriveForwardAlongPlannedPaths()]
    )
    """
    Differs from :attr:`RobotDemonstration.plan_adaptations` in letting the base drive
    to where it navigates instead of putting it there, forward along planned paths.
    """

    object_annotation_types: dict[SceneObjectName, type[IsGraspable]] = field(
        default_factory=dict
    )
    """
    What the objects the plan acts on are, by their identifier; every other object on
    the table is decoration.
    """

    floor_name: str = "terrace_floor"
    """
    The name of the floor the PR2 plans its paths over.
    """

    floor_size: Scale = field(default_factory=lambda: Scale(x=4.6, y=3.2, z=0.005))
    """
    The size of the floor the PR2 plans its paths over, centered below the table: a band
    around the table, whose width sets how far from the table a path runs.
    """

    floor_depth: float = 0.02
    """
    How far below the terrace's top the floor lies, so the terrace hides it.
    """

    scene: FestiveScene = field(default_factory=FestiveScene.from_file)
    """
    The table's objects and the camera.
    """

    robot_start: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(
            x=-0.342, y=1.47, yaw=-math.pi / 2
        )
    )
    """
    Where the PR2 stands before the plan begins, behind the table and facing it.
    """

    presenting_spot: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(
            x=0.285, y=-0.78, yaw=-math.pi / 2
        )
    )
    """
    Where the PR2 stands to hold the cup up to the camera: between the table and the
    camera, facing the camera, its right hand in the middle of the camera's view.
    """

    presenting_approach_distance: float = 0.3
    """
    How far in front of :attr:`presenting_spot` the PR2's path ends, in meters, before
    it steps back to the table to hold the cup up.
    """

    path_clearance: float = 0.15
    """
    How much further than its radius the base keeps from the table on a planned path,
    in meters.
    """

    cup_distance_to_camera: float = 0.35
    """
    How far in front of the camera the cup is held, in meters.
    """

    cup_drop_below_camera: float = 0.1
    """
    How far below the camera's height the cup is held, in meters.
    """

    def scene_specification(self) -> WorldSpecification:
        """
        :return: The table, the terrace and Bremen behind them.
        """
        return WorldSpecification.from_urdf(
            file_path=str(SceneFile.ENVIRONMENT),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(SceneFile.RESOURCES)]
            ),
        )

    def robot_specification(self) -> RobotSpecification:
        """
        :return: The PR2, placed at :attr:`robot_start` through its odom.
        """
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            localization_pose=self.robot_start.to_transform(),
        )

    def is_scene_populated(self, *, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(
            name=self.floor_name
        )

    def populate_scene(self, *, world: World) -> None:
        """
        Put the table's objects where they start, annotated as
        :attr:`object_annotation_types` says, and lay the floor the PR2 plans its paths
        over.
        """
        for scene_object in self.scene.objects:
            scene_object.spawn(
                world=world,
                semantic_annotation_type=self.object_annotation_types.get(
                    scene_object.identifier, Decor
                ),
            )
        Floor.create_with_new_body_in_world(
            name=self.floor_name,
            world=world,
            world_root_T_self=ScenePose.from_xyz_rpy(
                x=0.0, y=0.0, z=-self.floor_depth
            ).to_transform(world=world),
            scale=self.floor_size,
        )

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=self.used_robot
                )[0]
            )
        ]

    def planned_drive(
        self, *, world: World, goal: ScenePose
    ) -> PathPlanningNavigateAction:
        """
        :param world: The world the goal is expressed in.
        :param goal: Where the base is to stand.
        :return: The step driving the base there along a path around the table.
        """
        return PathPlanningNavigateAction(
            planar_goal_pose=goal.to_planar_pose(world=world),
            obstacle_clearance=self.path_clearance,
        )

    def presenting_steps(
        self, *, world: World, robot: PR2, arm: Arm
    ) -> list[StatechartNode]:
        """
        :param world: The world the plan runs in.
        :param robot: The PR2.
        :param arm: The arm holding the cup.
        :return: The steps carrying the cup around the table to the camera and holding
            it up in front of the camera.
        """
        camera = self.scene.camera
        return [
            ParkArmsAction(arms=robot.all_arms),
            self.planned_drive(
                world=world,
                goal=self.presenting_spot.moved_forward(
                    distance=self.presenting_approach_distance
                ),
            ),
            NavigateAction(
                planar_goal_pose=self.presenting_spot.to_planar_pose(world=world)
            ),
            LookAtAction(look_target=camera.position.to_pose(world=world)),
            MoveManipulatorAction(
                arm=arm,
                goal_pose=camera.pose_in_front(
                    distance=self.cup_distance_to_camera,
                    drop=self.cup_drop_below_camera,
                    yaw=self.presenting_spot.yaw,
                ).to_pose(world=world),
            ),
        ]
