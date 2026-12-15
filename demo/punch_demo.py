"""
The PR2 of the group's New Year card at the festive table: it takes the ladle standing
in the Feuerzangenbowle, scoops up punch, pours it into the red cup next to the pot,
puts the ladle back, and brings the cup to the camera looking at the table.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
import trimesh

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.base import GoalAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
)
from coraplex.robot_plans.mixins import HasGraspableParameter
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from cramph.node import StatechartNode
from festive_table import FestiveTableDemonstration, SceneObjectName, ScenePose
from giskardpy.motion_statechart.binding_policy import GoalBindingPolicy
from giskardpy.motion_statechart.mixins import (
    HasGoalPoseParameter,
    HasOrientationThresholdParameter,
    HasPositionThresholdParameter,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    PouringCup,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Mesh, MeshFileFormat
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% the ladle


@dataclass(kw_only=True)
class LadleShape:
    """
    The shape of a ladle, in the ladle's frame: its origin is the center of the bowl's
    opening, the bowl opens along z, and the handle rises from the bowl's rim towards
    -x.
    """

    bowl_radius: float = 0.04
    """
    The outer radius of the half sphere the bowl is, in meters.
    """

    bowl_wall_thickness: float = 0.003
    """
    The thickness of the bowl's wall, in meters.
    """

    handle_radius: float = 0.006
    """
    The radius of the handle's round bar, in meters.
    """

    handle_length: float = 0.3
    """
    The length of the handle from the bowl's rim to the hook, in meters.
    """

    handle_elevation: float = math.radians(70.0)
    """
    How steeply the handle rises above the plane of the bowl's opening, in radians.
    """

    hook_length: float = 0.05
    """
    The length of the hook bent back down at the handle's end, in meters.
    """

    hook_bend: float = math.radians(100.0)
    """
    How far the hook is bent back from the handle's direction, in radians.
    """

    grip_distance: float = 0.24
    """
    Where along the handle, from the bowl's rim, the ladle is held, in meters.
    """

    color: Color = field(
        default_factory=lambda: Color.from_hexadecimal(hexadecimal_color="#b8b8bf")
    )
    """
    The color of the ladle's steel.
    """

    @property
    def handle_direction(self) -> np.ndarray:
        """
        The unit vector the handle runs along, from the bowl to the hook.
        """
        return np.array(
            [-math.cos(self.handle_elevation), 0.0, math.sin(self.handle_elevation)]
        )

    @property
    def handle_start(self) -> np.ndarray:
        """
        The point of the bowl's rim the handle starts at.
        """
        return np.array([-self.bowl_radius, 0.0, 0.0])

    @property
    def handle_end(self) -> np.ndarray:
        """
        The point the handle ends and the hook starts at.
        """
        return self.handle_start + self.handle_length * self.handle_direction

    @property
    def hook_end(self) -> np.ndarray:
        """
        The tip of the hook.
        """
        direction = math.pi - self.handle_elevation + self.hook_bend
        return self.handle_end + self.hook_length * np.array(
            [math.cos(direction), 0.0, math.sin(direction)]
        )

    def to_trimesh(self) -> trimesh.Trimesh:
        """
        :return: The ladle's surface: the bowl's wall turned about its axis, and the
            handle and hook as round bars with rounded joints.
        """
        inner_radius = self.bowl_radius - self.bowl_wall_thickness
        quarter_circle = np.linspace(0.0, math.pi / 2, 16)
        bowl_profile = np.vstack(
            [
                np.column_stack(
                    [
                        self.bowl_radius * np.sin(quarter_circle),
                        -self.bowl_radius * np.cos(quarter_circle),
                    ]
                ),
                np.column_stack(
                    [
                        inner_radius * np.sin(quarter_circle[::-1]),
                        -inner_radius * np.cos(quarter_circle[::-1]),
                    ]
                ),
            ]
        )
        parts = [
            trimesh.creation.revolve(linestring=bowl_profile, sections=48),
            trimesh.creation.cylinder(
                radius=self.handle_radius,
                segment=[self.handle_start, self.handle_end],
                sections=16,
            ),
            trimesh.creation.cylinder(
                radius=self.handle_radius,
                segment=[self.handle_end, self.hook_end],
                sections=16,
            ),
        ]
        for joint in (self.handle_start, self.handle_end, self.hook_end):
            sphere = trimesh.creation.icosphere(
                subdivisions=2, radius=self.handle_radius
            )
            sphere.apply_translation(joint)
            parts.append(sphere)
        return trimesh.util.concatenate(parts)

    def to_body_specification(self, *, name: str) -> BodySpecification:
        """
        :param name: The name of the ladle's body.
        :return: A body shaped like this ladle.
        """
        mesh = Mesh.from_trimesh(mesh=self.to_trimesh(), file_type=MeshFileFormat.OBJ)
        return BodySpecification(
            name=name,
            shapes=dataclasses.replace(mesh, color=self.color).as_shape_collection(),
        )

    def grip(self, *, ladle: PouringCup) -> GraspCandidate:
        """
        :param ladle: The ladle shaped like this.
        :return: The grasp holding the ladle at :attr:`grip_distance` along the handle,
            reached from the side the bowl faces away from, with the handle running
            between the fingers.
        """
        x, y, z = self.handle_start + self.grip_distance * self.handle_direction
        return GraspCandidate(
            graspable=ladle,
            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                x=x,
                y=y,
                z=z,
                pitch=self.handle_elevation - math.pi / 2,
                reference_frame=ladle.root,
            ),
        )


# %% moving the ladle


@dataclass(kw_only=True, eq=False, repr=False)
class MoveHeldObjectAction(
    GoalAction,
    HasGraspableParameter,
    HasGoalPoseParameter,
    HasPositionThresholdParameter,
    HasOrientationThresholdParameter,
):
    """
    Move :attr:`graspable`, which an arm holds, so that it ends up at :attr:`goal_pose`,
    turning it about its own origin on the way.
    """

    cruise_linear_velocity: float = 0.1
    """
    The speed of the held object's origin, in m/s.
    """

    cruise_angular_velocity: float = 0.5
    """
    How fast the held object turns, in rad/s.
    """

    def create_goal(self) -> StatechartNode:
        goal = CartesianPose(
            kinematic_chain=KinematicChain(
                root=self.controlled_root, tip=self.graspable.root
            ),
            goal_pose=self.goal_pose,
            cruise_linear_velocity=self.cruise_linear_velocity,
            cruise_angular_velocity=self.cruise_angular_velocity,
            position_threshold=self.position_threshold,
            orientation_threshold=self.orientation_threshold,
            goal_binding_policy=GoalBindingPolicy.Bind_on_start,
        )
        for node in self.keep_base_still():
            goal.add_node(node=node)
        return goal


# %% the demonstration


@dataclass(kw_only=True)
class PunchDemonstration(FestiveTableDemonstration):
    """
    The PR2 ladles itself a cup of Feuerzangenbowle at the festive table and brings it
    to the camera.
    """

    object_annotation_types: dict[SceneObjectName, type[IsGraspable]] = field(
        default_factory=lambda: {SceneObjectName.PUNCH_CUP: Cup}
    )

    ladle_shape: LadleShape = field(default_factory=LadleShape)
    """
    The shape of the ladle standing in the Feuerzangenbowle.
    """

    ladle_name: str = "ladle"
    """
    The name of the ladle's body.
    """

    ladle_start: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(
            x=0.696, y=0.06, z=0.825, yaw=-math.pi / 2
        )
    )
    """
    Where the ladle stands before the plan begins: its bowl in the punch on the PR2's
    side of the tongs, its handle leaning over the pot's rim towards the PR2.
    """

    ladle_in_punch: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(
            x=0.696, y=0.05, z=0.8, yaw=-math.pi / 2
        )
    )
    """
    Where the ladle dips into the punch to fill its bowl.
    """

    ladle_above_pot: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(
            x=0.696, y=0.085, z=1.0, yaw=-math.pi / 2
        )
    )
    """
    Where the ladle is held up out of the pot, its bowl clear of the rim.
    """

    ladle_height_above_cup: float = 0.14
    """
    How high above the cup's center the ladle's bowl is held to pour, in meters.
    """

    pouring_roll: float = math.radians(110.0)
    """
    How far the ladle is turned about the direction it points in to pour, in radians.
    """

    ladling_spot: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(x=0.75, y=0.85, yaw=-math.pi / 2)
    )
    """
    Where the PR2 stands to ladle the punch, to put the ladle back and to pick the cup
    up: behind the table, between the pot and the cup.
    """

    pouring_spot: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(x=0.75, y=1.0, yaw=-math.pi / 2)
    )
    """
    Where the PR2 stands to pour into the cup: further from the table than
    :attr:`ladling_spot`, so the ladle reaches over the cup with the elbow open.
    """

    ladling_approach_distance: float = 0.15
    """
    How far behind :attr:`ladling_spot` the PR2's path ends, in meters, before it steps
    up to the table.
    """

    def populate_scene(self, *, world: World) -> None:
        """
        Differs from :meth:`FestiveTableDemonstration.populate_scene` in also standing
        the ladle in the Feuerzangenbowle.
        """
        super().populate_scene(world=world)
        SemanticAnnotationWithRootSpecification(
            name=self.ladle_name,
            semantic_annotation_type=PouringCup,
            root_specification=self.ladle_shape.to_body_specification(
                name=self.ladle_name
            ),
        ).spawn(world=world, parent_T_self=self.ladle_start.to_transform())

    @staticmethod
    def ladle_moving_steps(
        *, world: World, ladle: PouringCup, goals: list[ScenePose]
    ) -> list[MoveHeldObjectAction]:
        """
        :param world: The world the goals are expressed in.
        :param ladle: The held ladle.
        :param goals: Where the ladle is to be, one after the other.
        :return: The steps moving the ladle through `goals`.
        """
        return [
            MoveHeldObjectAction(graspable=ladle, goal_pose=goal.to_pose(world=world))
            for goal in goals
        ]

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Ladle punch into the cup, put the ladle back into the Feuerzangenbowle, and
        bring the cup to the camera.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        arm = robot.right_arm
        (ladle,) = world.get_semantic_annotations_by_type(
            semantic_annotation_type=PouringCup
        )
        (cup,) = world.get_semantic_annotations_by_type(semantic_annotation_type=Cup)
        grip = self.ladle_shape.grip(ladle=ladle)
        cup_start = self.scene.object_named(identifier=SceneObjectName.PUNCH_CUP).start
        ladle_above_cup = ScenePose.from_xyz_rpy(
            x=cup_start.x,
            y=cup_start.y,
            z=cup_start.z + self.ladle_height_above_cup,
            yaw=self.ladle_start.yaw,
        )
        ladle_pouring = ScenePose.from_xyz_rpy(
            x=ladle_above_cup.x,
            y=ladle_above_cup.y,
            z=ladle_above_cup.z,
            roll=self.pouring_roll,
            yaw=self.ladle_start.yaw,
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    self.planned_drive(
                        world=world,
                        goal=self.ladling_spot.moved_forward(
                            distance=-self.ladling_approach_distance
                        ),
                    ),
                    NavigateAction(
                        planar_goal_pose=self.ladling_spot.to_planar_pose(world=world)
                    ),
                    PickUpAction(grasp_candidate=grip, arm=arm),
                    *self.ladle_moving_steps(
                        world=world,
                        ladle=ladle,
                        goals=[self.ladle_in_punch, self.ladle_above_pot],
                    ),
                    NavigateAction(
                        planar_goal_pose=self.pouring_spot.to_planar_pose(world=world)
                    ),
                    *self.ladle_moving_steps(
                        world=world,
                        ladle=ladle,
                        goals=[ladle_above_cup, ladle_pouring, ladle_above_cup],
                    ),
                    NavigateAction(
                        planar_goal_pose=self.ladling_spot.to_planar_pose(world=world)
                    ),
                    *self.ladle_moving_steps(
                        world=world, ladle=ladle, goals=[self.ladle_above_pot]
                    ),
                    PlaceAction(
                        arm=arm,
                        graspable=ladle,
                        goal_pose=self.ladle_start.to_pose(world=world),
                    ),
                    ParkArmsAction(arms=[arm]),
                    PickUpAction(
                        grasp_candidate=GraspCandidate(
                            graspable=cup,
                            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                                yaw=-math.pi / 2, reference_frame=cup.root
                            ),
                        ),
                        arm=arm,
                    ),
                    *self.presenting_steps(world=world, robot=robot, arm=arm),
                ]
            )
        )
        return statechart


def main() -> None:
    """
    Run the demonstration.
    """
    PunchDemonstration().run()


if __name__ == "__main__":
    main()
