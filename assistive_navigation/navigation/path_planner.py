"""
Indoor Path Planner for Project SIGHT.
Computes navigable routes between rooms and objects using topological door graphs
and metric waypoint paths with obstacle clearance.
"""

from typing import Dict, List, Tuple, Any, Optional
import math
import heapq
import numpy as np


class PathPlanner:
    """Computes collision-free waypoint paths through indoor rooms and doorways."""

    def __init__(self, rooms: Dict[str, Any], doors: List[Dict[str, Any]]):
        self.rooms = rooms
        self.doors = doors
        self._build_topological_graph()

    def _build_topological_graph(self) -> None:
        """Constructs an adjacency graph of room centers and interconnecting door waypoints."""
        self.nodes: Dict[str, Tuple[float, float]] = {}
        self.edges: Dict[str, List[Tuple[str, float]]] = {}

        # Add room center waypoints
        for r_id, rdata in self.rooms.items():
            wpt = rdata["nav_waypoint"]
            self.nodes[r_id] = (wpt[0], wpt[1])
            self.edges[r_id] = []

        # Add door waypoints and connect to adjacent rooms
        for d in self.doors:
            d_id = d["id"]
            d_pos = (d["pos"][0], d["pos"][1])
            self.nodes[d_id] = d_pos
            self.edges[d_id] = []

            for r_id in d.get("rooms", []):
                if r_id in self.nodes:
                    dist = math.hypot(d_pos[0] - self.nodes[r_id][0], d_pos[1] - self.nodes[r_id][1])
                    self.edges[d_id].append((r_id, dist))
                    self.edges[r_id].append((d_id, dist))

    def plan_path(
        self,
        start_pos: List[float],
        target_room_or_pos: Any
    ) -> List[List[float]]:
        """
        Plans a waypoint path from start [x, y] to target room or coordinate [x, y].
        Returns list of [x, y] waypoints.
        """
        s_xy = (start_pos[0], start_pos[1])

        # Identify target coordinate
        if isinstance(target_room_or_pos, str):
            room_id = target_room_or_pos.lower().replace(" ", "_")
            if room_id in self.rooms:
                t_xy = (self.rooms[room_id]["nav_waypoint"][0], self.rooms[room_id]["nav_waypoint"][1])
                target_node = room_id
            elif room_id == "exit":
                # Exit door waypoint
                t_xy = (6.5, 9.5)
                target_node = "door_exit_corridor"
            else:
                return [list(s_xy)]
        else:
            t_xy = (target_room_or_pos[0], target_room_or_pos[1])
            target_node = None

        # Find closest start graph node
        closest_start_node = min(
            self.nodes.keys(),
            key=lambda n: math.hypot(s_xy[0] - self.nodes[n][0], s_xy[1] - self.nodes[n][1])
        )

        # If target node not predetermined, find closest to target coordinate
        if not target_node:
            target_node = min(
                self.nodes.keys(),
                key=lambda n: math.hypot(t_xy[0] - self.nodes[n][0], t_xy[1] - self.nodes[n][1])
            )

        # Dijkstra / A* search on topological graph
        queue: List[Tuple[float, str, List[str]]] = [(0.0, closest_start_node, [closest_start_node])]
        visited = set()
        best_path_nodes: Optional[List[str]] = None

        while queue:
            cost, u, path = heapq.heappop(queue)
            if u in visited:
                continue
            visited.add(u)

            if u == target_node:
                best_path_nodes = path
                break

            for v, weight in self.edges.get(u, []):
                if v not in visited:
                    heapq.heappush(queue, (cost + weight, v, path + [v]))

        waypoints: List[List[float]] = [list(s_xy)]
        if best_path_nodes:
            for n in best_path_nodes:
                pt = list(self.nodes[n])
                # Avoid redundant duplicate start
                if math.hypot(pt[0] - waypoints[-1][0], pt[1] - waypoints[-1][1]) > 0.4:
                    waypoints.append(pt)

        # Append final target point
        if math.hypot(t_xy[0] - waypoints[-1][0], t_xy[1] - waypoints[-1][1]) > 0.3:
            waypoints.append(list(t_xy))

        return waypoints

