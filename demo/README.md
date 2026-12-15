# Feuerzangenbowle demo

The New Year card scene as a coraplex robot demonstration. The PR2 takes the ladle
standing in the Feuerzangenbowle, scoops up punch, pours it into the red cup next to the
pot, puts the ladle back, and brings the cup to the camera looking at the table.

## Files

| File | What it does |
|---|---|
| `punch_demo.py` | The demonstration: the plan, the ladle and the action that moves it. |
| `festive_table.py` | Loads the table, its decoration and the camera from the card scene, spawns the PR2 and the floor, plans the drives around the table, and hands the cup to the camera. |
| `card_look.py` | Optional: gives a finished recording the card's camera, lighting, labels and fireworks. |
| `resources/` | The card's cramera scene: `scene.json`, `environment.urdf`, `meshes/`, `lighting.json`, `trajectory.json`. |

All of them have to stay in one folder, since `punch_demo.py` and `card_look.py` import
`festive_table.py` from next to them.

`resources/` is a copy of the card bundle's scene folder
(`viewer/scenes/festive_table_pr2_festive_tea_4_fireworks/`) with one change: the card
robot's `odom` link and its `map_T_odom` joint are removed from the end of
`environment.urdf`. The demo spawns its own PR2.

## Requirements

A cram_3 checkout with coraplex, giskardpy and semantic_digital_twin installed, and
cramera. Nothing else is needed.

## Running it

From this folder:

```
cramera-onboard punch_demo.py --name festive_punch --task "PR2: ladles Feuerzangenbowle into a cup and hands the cup to the camera - under fireworks"
python card_look.py ~/.cramera/scenes/festive_punch
```

The run takes about three minutes in real time. Then start `cramera` and pick
`festive_punch`.

## How it works

- **The ladle** is not an asset. `LadleShape` builds a simple steel ladle (bowl, handle,
  hook) when the scene is set up, and the scene marks it as a `PouringCup`.
- **The plan:**
  1. The PR2 drives around behind the table.
  2. It grips the ladle's handle and dips the ladle into the punch.
  3. It steps back and tips the bowl sideways over the cup.
  4. It puts the ladle back and picks up the cup.
  5. It drives to the camera and holds the cup up in front of it.
- **`MoveHeldObjectAction`** moves the held ladle itself rather than the gripper, so the
  bowl stays over the cup while it tips.
- **Changing it:** the positions and angles are fields of `PunchDemonstration`, such as
  `ladle_in_punch`, `ladle_above_pot`, `ladle_height_above_cup`, `pouring_roll`,
  `ladling_spot` and `pouring_spot`.
