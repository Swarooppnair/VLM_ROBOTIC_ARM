"""
Spatial Mapping and Occupancy Grid.
Maintains continuous 2D floor grid, tracks obstacles, and computes omnidirectional clearances.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from assistive_navigation.simulation.scenes import SceneObject


class SpatialGridMap:
    """Discretized 2D occupancy grid for navigation and spatial clearance."""

    def __init__(
        self,
        bounds: List[float] = [0.0, 0.0, 13.0, 10.0],
        resolution: float = 0.10  # 10 cm grid cells
    ):
        self.xmin, self.ymin, self.xmax, self.ymax = bounds[0], bounds[1], bounds[2], bounds[3]
        self.res = resolution
        self.width_cells = int(np.ceil((self.xmax - self.xmin) / self.res))
        self.height_cells = int(np.ceil((self.ymax - self.ymin) / self.res))

        # 0 = Free, 1 = Occupied/Obstacle, 2 = Doorway
        self.grid = np.zeros((self.height_cells, self.width_cells), dtype=np.uint8)

    def world_to_grid(self, wx: float, wy: float) -> Tuple[int, int]:
        gx = int((wx - self.xmin) / self.res)
        gy = int((wy - self.ymin) / self.res)
        gx = max(0, min(self.width_cells - 1, gx))
        gy = max(0, min(self.height_cells - 1, gy))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        wx = self.xmin + (gx + 0.5) * self.res
        wy = self.ymin + (gy + 0.5) * self.res
        return wx, wy

    def populate_from_scene(
        self,
        objects: List[SceneObject],
        doors: List[Dict[str, Any]],
        inflation_radius: float = 0.35  # Inflate obstacles by avatar body radius
    ) -> None:
        """Fills grid with walls, obstacles with safety inflation, and doorways."""
        self.grid.fill(0)

        # Mark outer walls
        self.grid[0, :] = 1
        self.grid[-1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, -1] = 1

        # Mark internal room divider walls
        # x = 5.0 divider
        gx5, _ = self.world_to_grid(5.0, 0.0)
        self.grid[:, gx5] = 1
        # x = 8.0 divider
        gx8, _ = self.world_to_grid(8.0, 0.0)
        self.grid[:, gx8] = 1
        # y = 5.0 horizontal divider
        _, gy5 = self.world_to_grid(0.0, 5.0)
        self.grid[gy5, :] = 1

        # Carve open doorways in walls
        for d in doors:
            dx, dy = d["pos"][0], d["pos"][1]
            dgx, dgy = self.world_to_grid(dx, dy)
            span = int(0.7 / self.res)
            # Carve opening
            self.grid[max(0, dgy - span):min(self.height_cells, dgy + span + 1),
                      max(0, dgx - span):min(self.width_cells, dgx + span + 1)] = 0

        # Mark scene obstacles with safety inflation margin
        inf_cells = int(inflation_radius / self.res)
        for obj in objects:
            if not obj.is_obstacle:
                continue
            # Ground obstacles or head hazards
            half_x = obj.size[0] / 2.0
            half_y = obj.size[1] / 2.0
            g_xmin, g_ymin = self.world_to_grid(obj.position[0] - half_x, obj.position[1] - half_y)
            g_xmax, g_ymax = self.world_to_grid(obj.position[0] + half_x, obj.position[1] + half_y)

            # Apply inflation
            i_xmin = max(0, g_xmin - inf_cells)
            i_xmax = min(self.width_cells - 1, g_xmax + inf_cells)
            i_ymin = max(0, g_ymin - inf_cells)
            i_ymax = min(self.height_cells - 1, g_ymax + inf_cells)

            self.grid[i_ymin:i_ymax + 1, i_xmin:i_xmax + 1] = 1

    def is_cell_walkable(self, gx: int, gy: int) -> bool:
        if 0 <= gx < self.width_cells and 0 <= gy < self.height_cells:
            return self.grid[gy, gx] == 0
        return False

    def is_world_walkable(self, wx: float, wy: float) -> bool:
        gx, gy = self.world_to_grid(wx, wy)
        return self.is_cell_walkable(gx, gy)

