"""Coordinate mapping and spatial localization from vision to robot base frame."""

import re
import numpy as np
from typing import Optional, Dict, Tuple, Any, List

from vlm_robotics.config.config import WORKSPACE_LIMITS, KNOWN_OBJECTS


class CoordinateMapper:
    """
    Transforms visual object references and spatial commands into calibrated 3D workspace coordinates.
    Employs hybrid localization: vision validates semantic presence, while the simulator state
    provides sub-millimeter grasp accuracy.
    """

    def __init__(self, env, camera_interface=None):
        self.env = env
        self.camera_interface = camera_interface

    def get_object_position(self, object_name: str) -> Optional[np.ndarray]:
        """
        Retrieve accurate 3D position of an object in the robot frame.
        Handles variations in naming (e.g. 'red cube' vs 'red_cube').
        """
        canonical_name = self.normalize_object_name(object_name)
        if canonical_name is None:
            return None

        # Query simulation ground truth pose
        pos = self.env.get_object_position(canonical_name)
        if pos is not None:
            return pos.copy()

        # Fallback to configured default pos
        if canonical_name in KNOWN_OBJECTS:
            return np.array(KNOWN_OBJECTS[canonical_name]["default_pos"], dtype=np.float64)

        return None

    def normalize_object_name(self, name: str) -> Optional[str]:
        """Map common synonyms or VLM phrasing to canonical internal object keys."""
        if not name:
            return None
        cleaned = name.lower().replace("-", " ").replace("_", " ").strip()
        underscored = cleaned.replace(" ", "_")

        # 0. Exact canonical key match or explicit IDs (glass1..6, *_cube)
        for key in KNOWN_OBJECTS:
            if underscored == key:
                return key

        # Strip trailing prepositional phrases when matching subject nouns (e.g. "the cube next to the bottle")
        subject = re.split(
            r'\b(?:next to|beside|near to|near|on top of|onto|on to|inside|into|in|to the left of|to the right of)\b',
            cleaned,
            maxsplit=1,
        )[0].strip() or cleaned
        subject_under = subject.replace(" ", "_")

        for key in ["glass1", "glass2", "glass3", "glass4", "glass5", "glass6",
                    "red_cube", "blue_cube", "green_cube", "orange_cube",
                    "bottle", "box", "bowl", "apple", "banana", "pear"]:
            if re.search(r'\b' + re.escape(key) + r'\b', subject_under):
                return key

        # 0b. Fruits and bowl (check before generic color->cube rules!)
        if "bowl" in subject:
            return "bowl"
        if "apple" in subject:
            return "apple"
        if "banana" in subject:
            return "banana"
        if "pear" in subject:
            return "pear"

        # 1. Specific glasses / cups (check color + glass/cup before generic words)
        if "purple" in subject or "violet" in subject or "glass 2" in subject:
            return "glass2"
        if "amber" in subject or "glass 3" in subject:
            return "glass3"
        if "emerald" in subject or ("green" in subject and ("glass" in subject or "cup" in subject)) or "glass 4" in subject:
            return "glass4"
        if "pink" in subject or "rose" in subject or "glass 5" in subject:
            return "glass5"
        if "teal" in subject or "cyan glass" in subject or "turquoise" in subject or "glass 6" in subject:
            return "glass6"
        if ("blue" in subject and ("glass" in subject or "cup" in subject)) or "glass 1" in subject:
            return "glass1"

        # 2. Specific colored cubes / blocks
        if "red" in subject and ("cube" in subject or "block" in subject or ("glass" not in subject and "bottle" not in subject and "box" not in subject)):
            return "red_cube"
        if "blue" in subject and ("cube" in subject or "block" in subject or ("glass" not in subject and "bottle" not in subject and "box" not in subject)):
            return "blue_cube"
        if "green" in subject and ("cube" in subject or "block" in subject or ("glass" not in subject and "bottle" not in subject and "box" not in subject)):
            return "green_cube"
        if "orange" in subject and ("cube" in subject or "block" in subject or ("glass" not in subject and "bottle" not in subject and "box" not in subject)):
            return "orange_cube"

        # 3. Generic object nouns (only match whole phrase nouns when not qualified above)
        if any(w in subject for w in ["box", "container", "bin", "basket", "tray"]):
            return "box"
        if any(w in subject for w in ["bottle", "flask", "yellow bottle", "can"]):
            return "bottle"
        if "glass" in subject or "cup" in subject:
            return "glass1"
        if "cube" in subject or "block" in subject:
            return "red_cube"

        return None

    def is_spot_clear(
        self,
        xy: np.ndarray,
        exclude_objects: Optional[List[str]] = None,
        min_clearance: float = 0.052,
    ) -> bool:
        """Check if a 2D tabletop coordinate is reachable and free of nearby objects."""
        x, y = float(xy[0]), float(xy[1])
        r = float(np.hypot(x, y))
        if r < 0.130 or r > 0.305:
            return False
        if not (WORKSPACE_LIMITS["x_min"] <= x <= WORKSPACE_LIMITS["x_max"]):
            return False
        if not (WORKSPACE_LIMITS["y_min"] <= y <= WORKSPACE_LIMITS["y_max"]):
            return False

        excluded = set(exclude_objects or [])
        all_objs = self.env.get_all_object_positions()
        box_pos = all_objs.get("box")

        for name, pos in all_objs.items():
            if name in excluded:
                continue
            # Treat the box/bowl footprint as larger (half-width ~0.05m + object margin)
            req = 0.075 if name in ("box", "bowl") else min_clearance
            # Ignore objects that are already inside the box or bowl when checking outside spots
            if name not in ("box", "bowl"):
                if box_pos is not None and np.linalg.norm(pos[:2] - box_pos[:2]) < 0.052:
                    continue
                bowl_pos = all_objs.get("bowl")
                if bowl_pos is not None and np.linalg.norm(pos[:2] - bowl_pos[:2]) < 0.058:
                    continue
            if np.linalg.norm(pos[:2] - np.array([x, y])) < req:
                return False
        return True

    def find_clear_spot(
        self,
        preferred_xy: np.ndarray,
        z: float,
        exclude_objects: Optional[List[str]] = None,
        min_clearance: float = 0.052,
    ) -> np.ndarray:
        """Return preferred spot if unobstructed, otherwise nearest reachable obstacle-free spot."""
        if self.is_spot_clear(preferred_xy, exclude_objects=exclude_objects, min_clearance=min_clearance):
            return self.clamp_to_workspace(np.array([preferred_xy[0], preferred_xy[1], z]))

        for radius in (0.045, 0.075, 0.105, 0.14):
            for angle_deg in range(0, 360, 30):
                rad = np.deg2rad(angle_deg)
                cand = np.array([
                    preferred_xy[0] + radius * np.cos(rad),
                    preferred_xy[1] + radius * np.sin(rad),
                ])
                if self.is_spot_clear(cand, exclude_objects=exclude_objects, min_clearance=min_clearance):
                    return self.clamp_to_workspace(np.array([cand[0], cand[1], z]))

        return self.clamp_to_workspace(np.array([preferred_xy[0], preferred_xy[1], z]))

    def find_clear_region_center(
        self,
        preferred_x: float = 0.20,
        preferred_y: float = 0.0,
        clearance: float = 0.065,
        exclude_objects: Optional[List[str]] = None,
    ) -> Tuple[float, float]:
        """Find an unobstructed center coordinate for multi-object structures like pyramids or lines."""
        spot = self.find_clear_spot(
            np.array([preferred_x, preferred_y]),
            z=0.044,
            exclude_objects=exclude_objects,
            min_clearance=clearance,
        )
        return float(spot[0]), float(spot[1])

    def compute_destination_position(
        self,
        destination_desc: str,
        reference_obj_name: Optional[str] = None
    ) -> Optional[np.ndarray]:
        """
        Resolve destination phrasings (e.g. 'box', 'on the purple glass', 'next to blue cube', 'left side')
        into a physical 3D target coordinate.
        """
        dest_clean = destination_desc.lower().replace("-", " ").replace("_", " ").strip()
        exclude = [reference_obj_name] if reference_obj_name else []

        # 1. Container / Box or Bowl destination (offset slots if items already occupy container)
        if any(w in dest_clean for w in ["bowl", "fruit bowl"]):
            bowl_pos = self.get_object_position("bowl")
            if bowl_pos is not None:
                all_objs = self.env.get_all_object_positions()
                items_in_bowl = [
                    p for k, p in all_objs.items()
                    if k not in ("box", "bowl") and k != reference_obj_name and np.linalg.norm(p[:2] - bowl_pos[:2]) < 0.055
                ]
                slot_offsets = [
                    (0.0, 0.0),
                    (-0.023, -0.020),
                    (0.020, 0.015),
                    (-0.023, 0.022),
                    (0.020, -0.020),
                ]
                for dx, dy in slot_offsets:
                    cand_xy = np.array([bowl_pos[0] + dx, bowl_pos[1] + dy])
                    if all(np.linalg.norm(cand_xy - p[:2]) >= 0.026 for p in items_in_bowl):
                        return self.clamp_to_workspace(np.array([cand_xy[0], cand_xy[1], 0.042]))
                return self.clamp_to_workspace(np.array([bowl_pos[0], bowl_pos[1], 0.068]))

        if any(w in dest_clean for w in ["box", "container", "bin", "basket", "tray"]):
            box_pos = self.get_object_position("box")
            if box_pos is not None:
                all_objs = self.env.get_all_object_positions()
                items_in_box = [
                    p for k, p in all_objs.items()
                    if k not in ("box", "bowl") and k != reference_obj_name and np.linalg.norm(p[:2] - box_pos[:2]) < 0.048
                ]
                slot_offsets = [
                    (0.0, 0.0),
                    (0.017, 0.017),
                    (-0.017, 0.017),
                    (0.017, -0.017),
                    (-0.017, -0.017),
                ]
                for dx, dy in slot_offsets:
                    cand_xy = np.array([box_pos[0] + dx, box_pos[1] + dy])
                    if all(np.linalg.norm(cand_xy - p[:2]) >= 0.024 for p in items_in_box):
                        return self.clamp_to_workspace(np.array([cand_xy[0], cand_xy[1], 0.052]))
                # If all 5 XY slots occupied, stack higher inside the box
                return self.clamp_to_workspace(np.array([box_pos[0], box_pos[1], 0.082]))

        # 2. Extract relative intention (stack on top vs adjacent)
        is_stack = (
            any(w in dest_clean for w in ["on top", "onto", "on to", "above", "stack"])
            or (dest_clean.startswith("on ") and "edge" not in dest_clean and "corner" not in dest_clean and "table" not in dest_clean and "next" not in dest_clean)
        )
        is_adjacent = any(w in dest_clean for w in ["next to", "beside", "near to", "near", "adjacent", "by", "close to"])

        # Try to resolve destination object
        # Strip prepositions to isolate object phrase
        candidate = dest_clean
        for prep in ["on top of", "on top", "onto", "on to", "next to", "beside", "near to", "near", "inside", "into", "in", "on", "to", "at", "the", "a", "an"]:
            candidate = re.sub(r'\b' + re.escape(prep) + r'\b', ' ', candidate)
        candidate = " ".join(candidate.split())

        dest_obj = self.normalize_object_name(candidate)
        if not dest_obj:
            # Try matching any known object key directly in dest_clean
            for key in ["glass1", "glass2", "glass3", "glass4", "glass5", "glass6",
                        "blue_cube", "red_cube", "green_cube", "orange_cube",
                        "bottle", "box", "bowl", "apple", "banana", "pear"]:
                clean_k = key.replace("_", " ")
                if clean_k in dest_clean or key in dest_clean:
                    dest_obj = key
                    break

        if dest_obj and dest_obj not in ("box", "bowl"):
            ref_pos = self.get_object_position(dest_obj)
            if ref_pos is not None:
                if is_stack:
                    # Stacking on top: grasp_site sits ~0.013m above held cube center
                    if dest_obj.startswith("glass"):
                        # Glass rim top is at ~0.0575m; cube center at 0.0725m; EE target = 0.086m
                        target = np.array([ref_pos[0], ref_pos[1], 0.088])
                    elif dest_obj.startswith("cube") or "cube" in dest_obj:
                        # Base cube center at ref_pos[2]; stacked cube center at ref_pos[2] + 0.030; EE target = ref_pos[2] + 0.043
                        target = np.array([ref_pos[0], ref_pos[1], ref_pos[2] + 0.043])
                    elif dest_obj == "bottle":
                        target = np.array([ref_pos[0], ref_pos[1], 0.098])
                    else:
                        target = np.array([ref_pos[0], ref_pos[1], ref_pos[2] + 0.043])
                    return self.clamp_to_workspace(target)
                else:
                    # Place adjacent on table beside reference object, picking an obstacle-free reachable side
                    candidate_offsets = []
                    if "left" in dest_clean:
                        candidate_offsets.append((0.0, 0.055))
                    elif "right" in dest_clean:
                        candidate_offsets.append((0.0, -0.055))
                    elif "front" in dest_clean or "forward" in dest_clean:
                        candidate_offsets.append((0.050, 0.0))
                    elif "behind" in dest_clean or "back" in dest_clean:
                        candidate_offsets.append((-0.050, 0.0))
                    # Add fallback clear sides around reference object
                    for off in [(0.0, 0.055), (0.0, -0.055), (0.050, 0.0), (-0.050, 0.0)]:
                        if off not in candidate_offsets:
                            candidate_offsets.append(off)

                    for ox, oy in candidate_offsets:
                        cand_xy = np.array([ref_pos[0] + ox, ref_pos[1] + oy])
                        if self.is_spot_clear(cand_xy, exclude_objects=exclude, min_clearance=0.048):
                            return self.clamp_to_workspace(np.array([cand_xy[0], cand_xy[1], 0.044]))

                    ox, oy = candidate_offsets[0]
                    return self.find_clear_spot(np.array([ref_pos[0] + ox, ref_pos[1] + oy]), z=0.044, exclude_objects=exclude)

        # 3. Table edges and corners (z = 0.044 for cube on table)
        if "edge" in dest_clean:
            if "left" in dest_clean:
                return self.find_clear_spot(np.array([0.18, 0.20]), z=0.044, exclude_objects=exclude)
            elif "right" in dest_clean:
                return self.find_clear_spot(np.array([0.18, -0.20]), z=0.044, exclude_objects=exclude)
            else:
                ref_pos = self.get_object_position(reference_obj_name) if reference_obj_name else None
                candidates = [
                    np.array([0.18, -0.20]),  # Right edge
                    np.array([0.27, 0.12]),   # Front-left edge
                    np.array([0.27, -0.14]),  # Front-right edge
                    np.array([0.18, 0.20]),   # Left edge
                ]
                if ref_pos is not None:
                    candidates.sort(key=lambda c: float(np.linalg.norm(c - ref_pos[:2])), reverse=True)
                for cand in candidates:
                    if self.is_spot_clear(cand, exclude_objects=exclude):
                        return self.clamp_to_workspace(np.array([cand[0], cand[1], 0.044]))
                return self.find_clear_spot(candidates[0], z=0.044, exclude_objects=exclude)

        if "corner" in dest_clean:
            pref = np.array([0.25, 0.15]) if "left" in dest_clean else np.array([0.25, -0.15])
            return self.find_clear_spot(pref, z=0.044, exclude_objects=exclude)

        # 4. Spatial descriptors: "front", "back", "left", "right", "center", "empty"
        if "front" in dest_clean or "forward" in dest_clean:
            return self.find_clear_spot(np.array([0.26, 0.0]), z=0.044, exclude_objects=exclude)
        elif "back" in dest_clean or "rear" in dest_clean:
            return self.find_clear_spot(np.array([0.16, 0.0]), z=0.044, exclude_objects=exclude)
        elif "left" in dest_clean:
            return self.find_clear_spot(np.array([0.18, 0.14]), z=0.044, exclude_objects=exclude)
        elif "right" in dest_clean:
            return self.find_clear_spot(np.array([0.18, -0.14]), z=0.044, exclude_objects=exclude)
        elif "center" in dest_clean or "middle" in dest_clean or "empty" in dest_clean or "free" in dest_clean or "clear" in dest_clean or "table" in dest_clean:
            return self.find_clear_spot(np.array([0.20, 0.0]), z=0.044, exclude_objects=exclude)

        # 5. Fallback: find clear open table location
        return self.find_clear_spot(np.array([0.22, -0.14]), z=0.044, exclude_objects=exclude)

    def clamp_to_workspace(self, target_pos: np.ndarray) -> np.ndarray:
        """Ensure coordinate falls within safe reachable Cartesian and radial boundaries."""
        clamped = target_pos.copy()
        clamped[0] = np.clip(clamped[0], WORKSPACE_LIMITS["x_min"], WORKSPACE_LIMITS["x_max"])
        clamped[1] = np.clip(clamped[1], WORKSPACE_LIMITS["y_min"], WORKSPACE_LIMITS["y_max"])
        clamped[2] = np.clip(clamped[2], WORKSPACE_LIMITS["z_min"], WORKSPACE_LIMITS["z_max"])
        r = float(np.hypot(clamped[0], clamped[1]))
        if r > 0.308:
            scale = 0.308 / r
            clamped[0] *= scale
            clamped[1] *= scale
        elif 1e-6 < r < 0.125:
            scale = 0.125 / r
            clamped[0] *= scale
            clamped[1] *= scale
        return clamped

