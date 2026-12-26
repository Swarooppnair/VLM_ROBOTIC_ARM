"""
AI2-THOR Compatibility Adapter for Project SIGHT.
Implements the official AI2-THOR Controller interface contract:
controller.step(action=...), event.frame, event.depth_frame, event.metadata.
Enables transparent execution on Windows and multi-platform environments.
"""

from typing import Dict, List, Any, Optional
import numpy as np
from assistive_navigation.simulation.indoor_environment import IndoorSimulationEnvironment


class AI2ThorEvent:
    """Emulates an AI2-THOR Step Event."""
    def __init__(self, step_result: Dict[str, Any]):
        self.raw = step_result
        self.frame: np.ndarray = step_result.get("rgb", np.zeros((480, 640, 3), dtype=np.uint8))
        self.depth_frame: np.ndarray = step_result.get("depth", np.zeros((480, 640), dtype=np.float32))

        # Metadata dictionary mirroring AI2-THOR structure
        pos = step_result.get("position", [0.0, 0.0, 1.6])
        self.metadata = {
            "lastActionSuccess": step_result.get("success", True),
            "errorMessage": step_result.get("collision_info", {}).get("message", "") if step_result.get("collision_info") else "",
            "agent": {
                "position": {"x": pos[0], "y": pos[2], "z": pos[1]},
                "rotation": {"x": step_result.get("pitch", 0.0), "y": step_result.get("yaw", 0.0), "z": 0.0},
                "cameraHorizon": step_result.get("pitch", 0.0),
                "isStanding": True
            },
            "objects": [
                {
                    "objectId": obj["id"],
                    "objectType": obj["name"],
                    "distance": obj["distance_m"],
                    "visible": True,
                    "position": {
                        "x": obj["world_position"][0],
                        "y": obj["world_position"][2],
                        "z": obj["world_position"][1]
                    }
                }
                for obj in step_result.get("visible_objects", [])
            ],
            "sceneName": step_result.get("room", "living_room"),
            "collided": step_result.get("collision", False)
        }


class AI2ThorAdapter:
    """
    AI2-THOR Compatible Controller.
    Can be used as a drop-in replacement for `ai2thor.controller.Controller`.
    """
    def __init__(self, scene: str = "FloorPlan1", width: int = 640, height: int = 480, **kwargs):
        self.scene = scene
        self.env = IndoorSimulationEnvironment()
        self.last_event = AI2ThorEvent(self.env.last_step_event or {})

    def step(self, action: str, **kwargs) -> AI2ThorEvent:
        """AI2-THOR standard step action."""
        # Map AI2-THOR action names
        action_map = {
            "MoveAhead": "move_ahead",
            "MoveBack": "move_back",
            "MoveLeft": "move_left",
            "MoveRight": "move_right",
            "RotateLeft": "rotate_left",
            "RotateRight": "rotate_right",
            "LookUp": "look_up",
            "LookDown": "look_down",
            "Teleport": "teleport"
        }
        internal_action = action_map.get(action, action)
        res = self.env.step(internal_action, **kwargs)
        self.last_event = AI2ThorEvent(res)
        return self.last_event

    def reset(self, scene: Optional[str] = None) -> AI2ThorEvent:
        """Reset scene."""
        if scene:
            self.scene = scene
        self.env = IndoorSimulationEnvironment()
        self.last_event = AI2ThorEvent(self.env.last_step_event or {})
        return self.last_event

    def stop(self) -> None:
        """Clean up."""
        pass

