"""
Gives a cramera recording of :mod:`tea_demo` or :mod:`punch_demo` the look of the
group's New Year card: the card's camera, lighting and labels, and its fireworks over
the whole run.

Run it on the scene bundle ``cramera-onboard`` saved, such as ``python card_look.py
~/.cramera/scenes/festive_tea_cup``.
"""

from __future__ import annotations

import argparse
import bisect
import json
import shutil
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from typing_extensions import Any, Self

from festive_table import SceneFile, SceneKey, SceneObjectName

# %% the fireworks


@dataclass(kw_only=True)
class FireworkShow:
    """
    The fireworks of the card, with their poses over the card's recording, which is
    shown again and again for as long as a recording runs.
    """

    objects: list[dict[str, Any]]
    """
    The fireworks' entries in the card's scene description.
    """

    elapsed_times: list[float]
    """
    The seconds since the card's recording began, at each of its frames.
    """

    frames: list[dict[str, list[float]]]
    """
    The pose of every firework at each frame, by its trajectory key.
    """

    @classmethod
    def from_json(cls, *, scene: dict[str, Any], trajectory: dict[str, Any]) -> Self:
        """
        :param scene: The card's scene description.
        :param trajectory: The card's trajectory.
        :return: The fireworks the two documents describe.
        """
        objects = [
            entry
            for entry in scene[SceneKey.OBJECTS]
            if entry[SceneKey.IDENTIFIER].startswith(SceneObjectName.FIREWORK)
        ]
        keys = [entry[SceneKey.TRAJECTORY_KEY] for entry in objects]
        start = trajectory[SceneKey.FRAME_TIMES][0]
        return cls(
            objects=objects,
            elapsed_times=[time - start for time in trajectory[SceneKey.FRAME_TIMES]],
            frames=[
                {key: poses[key] for key in keys}
                for poses in trajectory[SceneKey.OBJECTS]
            ],
        )

    def firework_poses(self, *, elapsed_time: float) -> dict[str, list[float]]:
        """
        :param elapsed_time: The seconds since a recording began.
        :return: The pose of every firework at that moment, by its trajectory key.
        """
        time_in_show = elapsed_time % self.elapsed_times[-1]
        return self.frames[bisect.bisect_right(self.elapsed_times, time_in_show) - 1]


# %% the recording


@dataclass(kw_only=True)
class CardLook:
    """
    The card's look, given to a recording of the demonstration.
    """

    recording: Path
    """
    The folder of the scene bundle the run was saved as.
    """

    task: str | None = None
    """
    The task the scene picker shows for the recording; ``None`` keeps the one the
    recording was saved with.
    """

    @cached_property
    def card_scene(self) -> dict[str, Any]:
        """
        The card's scene description.
        """
        return json.loads(SceneFile.SCENE.read_text())

    @cached_property
    def fireworks(self) -> FireworkShow:
        """
        The card's fireworks.
        """
        return FireworkShow.from_json(
            scene=self.card_scene,
            trajectory=json.loads(SceneFile.TRAJECTORY.read_text()),
        )

    @cached_property
    def scene(self) -> dict[str, Any]:
        """
        The recording's scene description, changed in place until :meth:`save`.
        """
        return json.loads((self.recording / SceneFile.SCENE.name).read_text())

    @cached_property
    def trajectory(self) -> dict[str, Any]:
        """
        The recording's trajectory, changed in place until :meth:`save`.
        """
        return json.loads((self.recording / SceneFile.TRAJECTORY.name).read_text())

    def apply(self) -> None:
        """
        Give the recording the card's look, replacing what an earlier run of this left.
        """
        self.copy_presentation()
        self.add_fireworks()
        self.save()

    def copy_presentation(self) -> None:
        """
        Give the recording the card's camera, lighting and environment name, and
        :attr:`task` if there is one.
        """
        for key in (SceneKey.CAMERA, SceneKey.RENDERING, SceneKey.ENVIRONMENT_NAME):
            self.scene[key] = self.card_scene[key]
        shutil.copy(SceneFile.LIGHTING, self.recording / SceneFile.LIGHTING.name)
        if self.task is not None:
            self.scene[SceneKey.TASK] = self.task

    def add_fireworks(self) -> None:
        """
        Add the card's fireworks to the recording and set them off at every frame.
        """
        self.scene[SceneKey.OBJECTS] = [
            entry
            for entry in self.scene[SceneKey.OBJECTS]
            if not entry[SceneKey.IDENTIFIER].startswith(SceneObjectName.FIREWORK)
        ] + self.fireworks.objects
        shutil.copytree(
            SceneFile.FIREWORK_MESHES,
            self.recording / SceneFile.FIREWORK_MESHES.relative_to(SceneFile.RESOURCES),
            dirs_exist_ok=True,
        )
        start = self.trajectory[SceneKey.FRAME_TIMES][0]
        for poses, time in zip(
            self.trajectory[SceneKey.OBJECTS], self.trajectory[SceneKey.FRAME_TIMES]
        ):
            poses.update(self.fireworks.firework_poses(elapsed_time=time - start))

    def save(self) -> None:
        """
        Write the changed scene description and trajectory into the recording.
        """
        (self.recording / SceneFile.SCENE.name).write_text(json.dumps(self.scene))
        (self.recording / SceneFile.TRAJECTORY.name).write_text(
            json.dumps(self.trajectory)
        )


def main() -> None:
    """
    Give the recording the command line names the card's look.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording", type=Path, help="the scene bundle cramera-onboard saved"
    )
    parser.add_argument(
        "--task", help="the task the scene picker shows, instead of the recorded one"
    )
    arguments = parser.parse_args()
    CardLook(recording=arguments.recording, task=arguments.task).apply()


if __name__ == "__main__":
    main()
