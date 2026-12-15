"""
The PR2 of the group's New Year card at the festive table: it takes the teapot from its
warmer by the handle, pours tea into its cup, puts the pot back, and brings the cup to
the camera looking at the table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from coraplex.datastructures.enums import PouringSide
from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
)
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from festive_table import (
    FestiveTableDemonstration,
    SceneObjectName,
    ScenePose,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    PouringCup,
)

# %% the demonstration


@dataclass(kw_only=True)
class TeaDemonstration(FestiveTableDemonstration):
    """
    The PR2 pours itself a cup of tea at the festive table and brings it to the camera.
    """

    object_annotation_types: dict[SceneObjectName, type[IsGraspable]] = field(
        default_factory=lambda: {
            SceneObjectName.TEAPOT: PouringCup,
            SceneObjectName.TEA_CUP: Cup,
        }
    )

    teapot_spot: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(
            x=-0.462, y=0.95, yaw=-math.pi / 2
        )
    )
    """
    Where the PR2 stands to take the teapot from its warmer and to put it back.
    """

    cup_spot: ScenePose = field(
        default_factory=lambda: ScenePose.from_xyz_rpy(
            x=-0.275, y=0.87, yaw=-math.pi / 2
        )
    )
    """
    Where the PR2 stands to pour into the cup and to pick it up.
    """

    pouring_tilt_angle: float = 0.8
    """
    How far the teapot is tilted while pouring, in radians.
    """

    pouring_side_offset: float = 0.1569
    """
    Extra sideways offset of the pour point from the cup's center, in meters.
    """

    pouring_height: float = 0.223
    """
    Height of the gripper above the cup while pouring, in meters.
    """

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Pour a cup of tea, put the teapot back on its warmer, and bring the cup to the
        camera.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        arm = robot.right_arm
        (teapot,) = world.get_semantic_annotations_by_type(
            semantic_annotation_type=PouringCup
        )
        (cup,) = world.get_semantic_annotations_by_type(semantic_annotation_type=Cup)
        teapot_start = self.scene.object_named(identifier=SceneObjectName.TEAPOT).start
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    self.planned_drive(world=world, goal=self.teapot_spot),
                    PickUpAction(
                        grasp_candidate=GraspCandidate(
                            graspable=teapot,
                            grasp_pose=Pose3Dimensional.from_xyz_rpy(
                                yaw=math.pi, reference_frame=teapot.root
                            ),
                        ),
                        arm=arm,
                    ),
                    NavigateAction(
                        planar_goal_pose=self.cup_spot.to_planar_pose(world=world)
                    ),
                    PouringAction(
                        target_container=cup.root,
                        source_container=teapot,
                        arm=arm,
                        tilt_angle=self.pouring_tilt_angle,
                        pour_side=PouringSide.RIGHT,
                        pour_side_offset=self.pouring_side_offset,
                        pour_height=self.pouring_height,
                    ),
                    NavigateAction(
                        planar_goal_pose=self.teapot_spot.to_planar_pose(world=world)
                    ),
                    PlaceAction(
                        arm=arm,
                        graspable=teapot,
                        goal_pose=teapot_start.to_pose(world=world),
                    ),
                    ParkArmsAction(arms=[arm]),
                    NavigateAction(
                        planar_goal_pose=self.cup_spot.to_planar_pose(world=world)
                    ),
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
    TeaDemonstration().run()


if __name__ == "__main__":
    main()
