"""
Smart Glasses AR HUD Overlay.
Renders 2D/3D hazard brackets, distance callouts, directional guidance arrows,
and OCR highlight ribbons onto the first-person camera feed.
"""

from typing import Dict, List, Tuple, Any, Optional
import math
import numpy as np
import cv2

from assistive_navigation.simulation.scenes import (
    HAZARD_CRITICAL, HAZARD_WARNING, HAZARD_INFO
)


class CameraOverlayRenderer:
    """Renders augmented reality overlays onto the wearer's first-person view."""

    @staticmethod
    def render_overlay(
        base_rgb: np.ndarray,
        visible_objects: List[Dict[str, Any]],
        nav_guidance: Optional[Dict[str, Any]] = None,
        primary_hazard: Optional[Dict[str, Any]] = None,
        ocr_items: Optional[List[Dict[str, Any]]] = None,
        heading_yaw: float = 0.0,
        room_name: str = "Living Room",
        nearest_clearance: float = 2.5
    ) -> np.ndarray:
        """Draws professional AR HUD overlay onto RGB camera frame."""
        frame = base_rgb.copy()
        H, W, _ = frame.shape

        # 1. Subtle Wearer Vignette / Smart Glasses Lens Frame Border
        cv2.rectangle(frame, (4, 4), (W - 5, H - 5), (60, 60, 60), 2)
        # Subtle Gaze Aim Reticle at center
        cx, cy = W // 2, H // 2
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (cx - 12, cy), (cx + 12, cy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 12), (cx, cy + 12), (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Draw Object / Hazard Bounding Brackets
        for obj in visible_objects:
            bbox = obj.get("bbox_2d")
            if not bbox:
                continue

            ymin, xmin, ymax, xmax = bbox
            h_lvl = obj.get("hazard_level", "NONE")
            dist = obj.get("distance_m", 0.0)
            name = obj.get("name", "Object")

            # Determine color scheme
            if h_lvl == HAZARD_CRITICAL:
                color = (0, 0, 240)        # Bold Red
                bg_color = (0, 0, 160)
            elif h_lvl == HAZARD_WARNING:
                color = (0, 140, 255)      # Amber Orange
                bg_color = (0, 100, 200)
            elif obj.get("is_interactable") or "item" in obj.get("id", ""):
                color = (0, 220, 120)      # Bright Green (findable item)
                bg_color = (0, 140, 80)
            else:
                color = (220, 200, 50)     # Cyan/Yellow Information
                bg_color = (140, 140, 40)

            # Draw stylized corner brackets instead of solid box
            corner_len = max(8, min(20, (xmax - xmin) // 4))
            t = 2
            # Top-left
            cv2.line(frame, (xmin, ymin), (xmin + corner_len, ymin), color, t)
            cv2.line(frame, (xmin, ymin), (xmin, ymin + corner_len), color, t)
            # Top-right
            cv2.line(frame, (xmax, ymin), (xmax - corner_len, ymin), color, t)
            cv2.line(frame, (xmax, ymin), (xmax, ymin + corner_len), color, t)
            # Bottom-left
            cv2.line(frame, (xmin, ymax), (xmin + corner_len, ymax), color, t)
            cv2.line(frame, (xmin, ymax), (xmin, ymax - corner_len), color, t)
            # Bottom-right
            cv2.line(frame, (xmax, ymax), (xmax - corner_len, ymax), color, t)
            cv2.line(frame, (xmax, ymax), (xmax, ymax - corner_len), color, t)

            # AR Distance Tag
            tag = f"{name} [{dist:.1f}m]"
            if h_lvl == HAZARD_CRITICAL:
                tag = f"! CRITICAL: {name} [{dist:.1f}m]"

            tag_y = max(18, ymin - 6)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(frame, (xmin, tag_y - th - 3), (xmin + tw + 6, tag_y + 3), (20, 20, 20), -1)
            cv2.rectangle(frame, (xmin, tag_y - th - 3), (xmin + tw + 6, tag_y + 3), color, 1)
            cv2.putText(frame, tag, (xmin + 3, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Directional Guidance Arrow Overlay (if active)
        if nav_guidance:
            action_type = nav_guidance.get("action_type")
            turn_deg = nav_guidance.get("turn_degrees", 0.0)

            if action_type == "walk":
                # Forward navigation chevron arrow pointing up
                arr_x, arr_y = cx, H - 75
                cv2.arrowedLine(frame, (arr_x, arr_y + 20), (arr_x, arr_y - 20), (0, 255, 100), 4, tipLength=0.35)
                cv2.putText(frame, f"WALK AHEAD ({nav_guidance.get('distance_m', 0.0)}m)", (arr_x - 65, arr_y + 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 100), 2, cv2.LINE_AA)
            elif action_type == "turn":
                # Turn arrow pointing left or right
                direction = "LEFT" if turn_deg > 0 else "RIGHT"
                arr_x, arr_y = cx, H - 75
                dx = -45 if turn_deg > 0 else 45
                cv2.arrowedLine(frame, (arr_x - dx // 2, arr_y), (arr_x + dx, arr_y), (0, 200, 255), 4, tipLength=0.35)
                cv2.putText(frame, f"TURN {direction} {int(abs(turn_deg))} deg", (arr_x - 55, arr_y + 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 2, cv2.LINE_AA)

        # 4. Critical Hazard Alert Banner (if critical hazard in view)
        if primary_hazard and primary_hazard.get("priority") == HAZARD_CRITICAL:
            p_msg = primary_hazard.get("warning_message", "CRITICAL HAZARD DETECTED")
            cv2.rectangle(frame, (0, 0), (W, 36), (0, 0, 220), -1)
            cv2.putText(frame, f"*** {p_msg} ***", (14, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        # 5. Top Telemetry Bar (Room, Heading, Clearance)
        top_bar_y = 36 if (primary_hazard and primary_hazard.get("priority") == HAZARD_CRITICAL) else 0
        cv2.rectangle(frame, (0, top_bar_y), (W, top_bar_y + 24), (25, 25, 25), -1)
        info_str = f"SIGHT HUD  |  {room_name.upper()}  |  HDG: {int(heading_yaw)} deg  |  CLEARANCE: {nearest_clearance:.2f}m"
        cv2.putText(frame, info_str, (12, top_bar_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 220, 255), 1, cv2.LINE_AA)

        # 6. OCR Text Overlay Box (if text was read)
        if ocr_items:
            best_ocr = ocr_items[0]
            txt_msg = f"OCR: {best_ocr['text']}"
            cv2.rectangle(frame, (10, H - 38), (W - 10, H - 10), (30, 45, 60), -1)
            cv2.rectangle(frame, (10, H - 38), (W - 10, H - 10), (0, 200, 255), 1)
            cv2.putText(frame, txt_msg[:68], (18, H - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        return frame

