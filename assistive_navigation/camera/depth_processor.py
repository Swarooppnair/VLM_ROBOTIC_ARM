"""
Depth Processor for Smart Glasses.
Computes metric distance sectors, depth colorization (TURBO), floor elevation gradients,
and point cloud back-projection for 3D spatial clearance.
"""

from typing import Dict, Tuple, Any, Optional
import numpy as np
import cv2


class DepthProcessor:
    """Processes metric depth arrays from smart glasses sensor for spatial clearance."""

    def __init__(self, min_depth: float = 0.2, max_depth: float = 8.0):
        self.min_depth = min_depth
        self.max_depth = max_depth

    def colorize_depth(self, depth_map: np.ndarray, colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
        """
        Colorizes a metric float32 depth map into an 8-bit RGB visualization.
        Near objects are bright/red; far objects are dark/violet (TURBO colormap).
        """
        clipped = np.clip(depth_map, self.min_depth, self.max_depth)
        normalized = ((clipped - self.min_depth) / (self.max_depth - self.min_depth) * 255.0).astype(np.uint8)
        # Invert so nearest objects pop with high visual contrast
        inverted = 255 - normalized
        colored = cv2.applyColorMap(inverted, colormap)
        return colored

    def analyze_spatial_sectors(self, depth_map: np.ndarray) -> Dict[str, Any]:
        """
        Divides depth into Left, Center, Right sectors and Ground, Mid, Head zones.
        Computes minimum and mean clearances.
        """
        H, W = depth_map.shape
        w3 = W // 3
        h_head = int(H * 0.30)
        h_mid = int(H * 0.65)

        # Sectors
        left_sector = depth_map[:, :w3]
        center_sector = depth_map[:, w3:2*w3]
        right_sector = depth_map[:, 2*w3:]

        # Zones
        head_zone = depth_map[:h_head, :]
        mid_zone = depth_map[h_head:h_mid, :]
        ground_zone = depth_map[h_mid:, :]

        # Forward corridor (center mid-height)
        corridor = depth_map[h_head:h_mid, w3:2*w3]

        def get_min_valid(arr):
            valid = arr[arr > self.min_depth]
            return float(np.min(valid)) if len(valid) > 0 else float(self.max_depth)

        def get_mean_valid(arr):
            valid = arr[arr > self.min_depth]
            return float(np.mean(valid)) if len(valid) > 0 else float(self.max_depth)

        min_corridor = get_min_valid(corridor)
        min_left = get_min_valid(left_sector)
        min_center = get_min_valid(center_sector)
        min_right = get_min_valid(right_sector)
        min_head = get_min_valid(head_zone)
        min_ground = get_min_valid(ground_zone)

        # Clear path status
        is_path_clear = min_corridor > 1.4

        # Nearest obstacle sector
        min_overall = min(min_left, min_center, min_right)
        if min_overall == min_center:
            closest_dir = "center"
        elif min_overall == min_left:
            closest_dir = "left"
        else:
            closest_dir = "right"

        return {
            "is_path_clear": is_path_clear,
            "corridor_clearance_m": round(min_corridor, 2),
            "left_clearance_m": round(min_left, 2),
            "center_clearance_m": round(min_center, 2),
            "right_clearance_m": round(min_right, 2),
            "head_clearance_m": round(min_head, 2),
            "ground_clearance_m": round(min_ground, 2),
            "closest_distance_m": round(min_overall, 2),
            "closest_direction": closest_dir
        }

    def depth_to_point_cloud(
        self,
        depth_map: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        step: int = 4
    ) -> np.ndarray:
        """Projects depth array into 3D points [N, 3] in camera coordinate frame."""
        H, W = depth_map.shape
        u_grid, v_grid = np.meshgrid(np.arange(0, W, step), np.arange(0, H, step))
        z_vals = depth_map[v_grid, u_grid]

        valid_mask = (z_vals > self.min_depth) & (z_vals < self.max_depth)
        z = z_vals[valid_mask]
        u = u_grid[valid_mask]
        v = v_grid[valid_mask]

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        pts = np.stack([x, y, z], axis=-1)
        return pts

