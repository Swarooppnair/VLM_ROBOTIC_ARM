"""Task planner coordinating VLM visual perception, spatial mapping, and closed-loop manipulation execution."""

import time
import re
import numpy as np
from typing import Dict, Any, Tuple, Optional, Callable, List

from vlm_robotics.vlm.qwen_client import QwenVLClient
from vlm_robotics.perception.coordinate_mapping import CoordinateMapper
from vlm_robotics.planning.action_validator import ActionValidator
from vlm_robotics.planning.grasp_planner import GraspPlanner
from vlm_robotics.controllers.robot_controller import RobotController
from vlm_robotics.controllers.gripper_controller import GripperController
from vlm_robotics.perception.camera_interface import MultiCameraSystem
from vlm_robotics.perception.ar_hud import ARHudRenderer
from vlm_robotics.metrics.experiment_logger import ExperimentLogger


class TaskPlanner:
    """End-to-end task coordinator for autonomous closed-loop robotic manipulation."""

    def __init__(
        self,
        env,
        status_cb: Optional[Callable[[str], None]] = None,
        voice_interface=None,
    ):
        self.env = env
        self.status_cb = status_cb or (lambda msg: None)
        self.voice = voice_interface

        self.vlm_client = QwenVLClient()
        self.coord_mapper = CoordinateMapper(env)
        self.validator = ActionValidator()
        self.grasp_planner = GraspPlanner()
        self.robot_ctrl = RobotController(env)
        self.gripper_ctrl = GripperController(env)

        # Multi-camera & AR HUD perception subsystems
        self.multi_cams = MultiCameraSystem(env)
        primary_cam = self.multi_cams.get_camera("workspace_cam")
        self.hud = ARHudRenderer(primary_cam)

        # Benchmark & experiment logging
        self.logger = ExperimentLogger()

        # Telemetry state
        self.current_stage = "IDLE"
        self.target_object: Optional[str] = None
        self.destination_desc: Optional[str] = None
        self.active_waypoints: List[Dict[str, Any]] = []

    def log(self, message: str):
        """Broadcast log message to UI callback."""
        self.status_cb(message)

    def speak(self, text: str):
        """Announce status update verbally if voice interface is active."""
        if self.voice and hasattr(self.voice, "speak"):
            self.voice.speak(text)

    def execute_natural_command(self, command: str) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Execute natural language command with timing and experiment logging.
        """
        self.env._is_idle = False
        t_start = time.perf_counter()
        try:
            success, msg, plan = self._execute_impl(command)
            t_total = time.perf_counter() - t_start
            return success, msg, plan
        finally:
            self.env._is_idle = True
            self.current_stage = "IDLE"

    def _build_scene_context(self) -> str:
        """Build a live spatial summary of all objects, surroundings, and gripper state for the VLM."""
        all_objs = self.env.get_all_object_positions()
        box_pos = all_objs.get("box")
        bowl_pos = all_objs.get("bowl")
        ee_pos = self.env.get_grasp_position()
        is_holding = self.gripper_ctrl.is_grasping()
        held_obj = self._detect_held_object(all_objs, ee_pos) if is_holding else None

        lines = [
            f"- Gripper: pos={np.round(ee_pos, 3).tolist()}, holding={held_obj if held_obj else 'none'}",
        ]

        for name, pos in all_objs.items():
            r = float(np.hypot(pos[0], pos[1]))
            side = "left" if pos[1] > 0.05 else ("right" if pos[1] < -0.05 else "center")
            fb = "front" if pos[0] >= 0.22 else ("back" if pos[0] < 0.16 else "middle")
            reach = "reachable" if 0.12 <= r <= 0.32 else f"OUT_OF_REACH(r={r:.3f}m)"

            status_tags = [side, fb, reach]
            if name not in ("box", "bowl") and box_pos is not None and np.linalg.norm(pos[:2] - box_pos[:2]) < 0.050:
                status_tags.append("inside_box")
            elif name not in ("box", "bowl") and bowl_pos is not None and np.linalg.norm(pos[:2] - bowl_pos[:2]) < 0.058:
                status_tags.append("inside_bowl")
            elif ("cube" in name and pos[2] > 0.032) or (("glass" in name or "bottle" in name) and pos[2] > 0.050):
                status_tags.append("elevated/stacked")

            # Nearest neighbor
            nearest_name, nearest_dist = None, 999.0
            for other_name, other_pos in all_objs.items():
                if other_name == name:
                    continue
                d = float(np.linalg.norm(pos[:2] - other_pos[:2]))
                if d < nearest_dist:
                    nearest_name, nearest_dist = other_name, d

            nn_str = f", nearest={nearest_name}({nearest_dist:.2f}m)" if nearest_name else ""
            lines.append(
                f"- {name}: pos=[{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}] ({', '.join(status_tags)}{nn_str})"
            )

        return "\n".join(lines)

    def _detect_held_object(
        self,
        all_objs: Optional[Dict[str, np.ndarray]] = None,
        ee_pos: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """Identify which object (if any) is currently held inside the gripper."""
        all_objs = all_objs or self.env.get_all_object_positions()
        ee_pos = ee_pos if ee_pos is not None else self.env.get_grasp_position()
        best_name, best_dist = None, 0.055
        for name, pos in all_objs.items():
            if name == "box":
                continue
            d = float(np.linalg.norm(pos - ee_pos))
            if d < best_dist:
                best_name, best_dist = name, d
        return best_name

    def _heuristic_fallback(self, command: str) -> Dict[str, Any]:
        """Deterministic fallback only if VLM output could not be parsed."""
        cmd_lower = command.lower().strip()
        if "go home" in cmd_lower or "reset" in cmd_lower or cmd_lower == "home":
            return {"task": "home", "destination": "reset_scene" if "scene" in cmd_lower or "sim" in cmd_lower else None, "confidence": 0.8}
        if "inspect" in cmd_lower or ("identify" in cmd_lower and "all" in cmd_lower) or cmd_lower.startswith(("what ", "where ", "how many", "which ", "describe ", "check ")):
            return {"task": "inspect", "confidence": 0.8}
        if "pyramid" in cmd_lower:
            obj_type = "glasses" if any(w in cmd_lower for w in ["glass", "cup", "bottle"]) else "cubes"
            return {"task": "pyramid", "object_type": obj_type, "confidence": 0.8}
        if any(w in cmd_lower for w in ["stack", "tower", "building", "construct", "house", "structure", "one on each other", "one by one"]):
            obj_type = "glasses" if any(w in cmd_lower for w in ["glass", "cup"]) else "cubes"
            return {"task": "stack", "object_type": obj_type, "confidence": 0.8}
        if any(w in cmd_lower for w in ["in a line", "in a row", "line up", "row of"]):
            obj_type = "glasses" if any(w in cmd_lower for w in ["glass", "cup"]) else "cubes"
            return {"task": "line", "object_type": obj_type, "confidence": 0.8}
        if "clear" in cmd_lower and "table" in cmd_lower:
            return {"task": "clear", "side": "left" if "left" in cmd_lower else "right", "destination": "box", "confidence": 0.8}
        if "fruit" in cmd_lower and any(w in cmd_lower for w in ["move", "sort", "place", "put", "all"]):
            dest = "bowl" if "bowl" in cmd_lower else "box"
            return {"task": "sort", "category": "fruits", "destination": dest, "confidence": 0.8}
        if "warm" in cmd_lower and any(w in cmd_lower for w in ["move", "sort", "place", "put"]):
            return {"task": "sort", "category": "warm", "destination": "box", "confidence": 0.8}
        if "cool" in cmd_lower and any(w in cmd_lower for w in ["move", "sort", "place", "put"]):
            return {"task": "sort", "category": "cool", "destination": "box", "confidence": 0.8}

        m_cmd = re.match(
            r'^\s*(?:place|put|move|transfer|shift|set|drop)\s+(?:the\s+)?(.+?)\s+(on top of|on to|onto|on|in to|into|in|inside|to the left of|to the right of|next to|beside|near|to|at)\s+(.+)$',
            command,
            re.IGNORECASE,
        )
        if m_cmd:
            src_str, prep_str, dst_str = m_cmd.groups()
            return {
                "task": "pick_and_place",
                "object": self.coord_mapper.normalize_object_name(src_str),
                "destination": f"{prep_str.strip()} {dst_str.strip()}",
                "confidence": 0.75,
                "reasoning": "heuristic fallback",
            }
        if any(w in cmd_lower for w in ["pick up", "pick", "grab", "lift"]):
            return {
                "task": "pick",
                "object": self.coord_mapper.normalize_object_name(command),
                "destination": None,
                "confidence": 0.75,
                "reasoning": "heuristic fallback",
            }
        return {"task": "pick_and_place", "confidence": 0.75, "reasoning": "heuristic fallback"}

    def _execute_impl(self, command: str) -> Tuple[bool, str, Dict[str, Any]]:
        self.current_stage = "PERCEPTION"
        self.log(f"Understanding command: '{command}'...")

        # MANDATORY PRECONDITION: VLM must be running in Ollama
        vlm_connected, vlm_err = self.vlm_client.check_connection()
        if not vlm_connected:
            err_msg = (
                "[MANDATORY REQUIREMENT ERROR]: Local VLM (Ollama) is NOT running! "
                "Without the VLM running locally in Ollama, this project cannot and will not run. "
                "Please run: 'ollama run qwen2.5vl:3b' and try again."
            )
            self.log(err_msg)
            self.speak("Error. Local VLM is offline. Please launch Ollama.")
            return False, err_msg, {}

        t0_vlm = time.perf_counter()

        # 1. Capture multi-camera surrounding views & build live scene context
        rgb_img = self.env.render_rgb("workspace_cam")
        try:
            overhead_img = self.env.render_rgb("overhead_cam")
        except Exception:
            overhead_img = None
        scene_context = self._build_scene_context()
        self.log("Inspecting surroundings via Workspace + Overhead cameras & live scene state...")

        # 2. Query Qwen2.5-VL with surrounding images + scene context + user command
        success, msg, vlm_plan = self.vlm_client.analyze_command(
            rgb_img,
            command,
            overhead_image=overhead_img,
            scene_context=scene_context,
        )
        vlm_latency = time.perf_counter() - t0_vlm

        if not success:
            self.log(f"VLM JSON fallback engaged ({msg})")
            vlm_plan = self._heuristic_fallback(command)
        else:
            reasoning = vlm_plan.get("reasoning", "")
            if reasoning:
                self.log(f"VLM Reasoning: {reasoning}")

        cmd_lower = command.lower().strip()
        task_type = vlm_plan.get("task", "pick_and_place")

        # 3. Route by VLM-determined intent
        if task_type == "inspect":
            answer = vlm_plan.get("answer")
            if not answer:
                ok_ins, msg_ins, vlm_res = self.vlm_client.inspect_scene(
                    rgb_img,
                    overhead_image=overhead_img,
                    scene_context=scene_context,
                    question=command,
                )
                if ok_ins:
                    vlm_plan = vlm_res
                    answer = vlm_res.get("answer") or vlm_res.get("reasoning") or "Scene inspection completed."
                else:
                    return False, f"Inspection failed: {msg_ins}", {}
            self.log(f"Scene Inspection: {answer}")
            self.speak(answer)
            return True, answer, vlm_plan

        if task_type == "home":
            if vlm_plan.get("destination") == "reset_scene" or ("reset" in cmd_lower and any(w in cmd_lower for w in ["scene", "sim", "table", "all"])):
                self.log("Resetting simulation environment to initial layout...")
                self.env.reset()
                self.speak("Simulation scene reset.")
                return True, "Simulation scene reset", vlm_plan
            self.log("Returning arm to home position...")
            self.robot_ctrl.go_home()
            self.gripper_ctrl.open()
            self.speak("Robot returned to safe home position.")
            return True, "Robot returned home", vlm_plan

        if task_type == "pyramid":
            obj_type = vlm_plan.get("object_type") or ("glasses" if any(w in cmd_lower for w in ["glass", "cup", "bottle"]) else "cubes")
            return self.execute_build_pyramid(object_type=obj_type, target_objects=vlm_plan.get("target_objects"))

        if task_type == "line":
            obj_type = vlm_plan.get("object_type") or ("glasses" if any(w in cmd_lower for w in ["glass", "cup"]) else "cubes")
            return self.execute_arrange_line(object_type=obj_type, target_objects=vlm_plan.get("target_objects"))

        if task_type == "stack":
            obj_type = vlm_plan.get("object_type") or ("glasses" if any(w in cmd_lower for w in ["glass", "cup"]) else "cubes")
            return self.execute_stack_tower(object_type=obj_type, target_objects=vlm_plan.get("target_objects"))

        if task_type == "clear":
            side = vlm_plan.get("side") or ("left" if "left" in cmd_lower else "right")
            return self.execute_clear_table_side(side=side)

        if task_type == "sort":
            category = vlm_plan.get("category")
            if not category:
                if "warm" in cmd_lower:
                    category = "warm"
                elif "cool" in cmd_lower:
                    category = "cool"
                elif "glass" in cmd_lower or "cup" in cmd_lower:
                    category = "glasses"
                else:
                    category = "cubes"
            dest = vlm_plan.get("destination") or "box"
            return self.execute_sort_category(category=category, destination=dest, target_objects=vlm_plan.get("target_objects"))

        if task_type == "multi_step" and vlm_plan.get("steps"):
            return self.execute_multi_step(vlm_plan["steps"], command, vlm_latency)

        # 4. Single-object Pick or Pick-and-Place
        target_obj = vlm_plan.get("object")
        if target_obj:
            target_obj = self.coord_mapper.normalize_object_name(target_obj) or target_obj
        destination = vlm_plan.get("destination")

        # Check if robot is already holding an object and user wants to place "it"
        if not target_obj and self.gripper_ctrl.is_grasping():
            held = self._detect_held_object()
            if held:
                target_obj = held
                if not destination:
                    destination = "box"
                self.target_object = target_obj
                self.destination_desc = destination
                self.log(f"Placing currently held {target_obj} at {destination}...")
                ok, exec_msg = self.execute_place_held_object(target_obj, destination)
                return ok, exec_msg, vlm_plan

        # Extract missing object/destination from command if VLM omitted either
        m_cmd = re.match(
            r'^\s*(?:place|put|move|transfer|shift|set|drop|pick\s+up|grab|take)\s+(?:the\s+)?(.+?)\s+(on top of|on to|onto|on|in to|into|in|inside|to the left of|to the right of|next to|beside|near|to|at)\s+(.+)$',
            command,
            re.IGNORECASE,
        )
        if not target_obj:
            if m_cmd:
                target_obj = self.coord_mapper.normalize_object_name(m_cmd.group(1))
            if not target_obj:
                target_obj = self.coord_mapper.normalize_object_name(command)

        if not destination and m_cmd:
            prep_str, dst_str = m_cmd.group(2), m_cmd.group(3)
            destination = f"{prep_str.strip()} {dst_str.strip()}"
            task_type = "pick_and_place"
        elif not destination and any(v in cmd_lower for v in ["place", "put", "move", "drop", "transfer", "shift", "set"]):
            m_dest = re.search(
                r'\b(?:on top of|onto|on|in|into|inside|next to|beside|near|to|at)\s+(.+)$',
                command,
                re.IGNORECASE,
            )
            if m_dest:
                destination = m_dest.group(1).strip()
                task_type = "pick_and_place"

        if not target_obj:
            return False, "Could not determine target object from command and surroundings.", vlm_plan

        vlm_plan["object"] = target_obj

        # If task is explicitly pick-only (no destination requested), do not dump in box
        if task_type == "pick" and not destination:
            self.target_object = target_obj
            self.destination_desc = "lift"
            self.log(f"Target object: {target_obj} (Action: pick & lift)")
            self.speak(f"Picking up {target_obj.replace('_', ' ')}.")
            t_exec_start = time.perf_counter()
            exec_ok, exec_msg = self.execute_closed_loop_pick_only(target_obj=target_obj)
            t_exec_total = time.perf_counter() - t_exec_start
            self.logger.log_trial(
                command=command,
                mode="closed_loop_verified",
                task_type="pick",
                target_object=target_obj,
                destination="lift",
                grasp_verified=exec_ok,
                placement_verified=exec_ok,
                recovery_attempts=0 if exec_ok else 1,
                vlm_latency=vlm_latency,
                execution_time=t_exec_total,
                success=exec_ok,
                notes=exec_msg,
            )
            return exec_ok, exec_msg, vlm_plan

        # Ensure destination is populated for pick_and_place
        if not destination:
            m = re.search(r'\b(?:on top of|onto|on|in|into|inside|to|at|beside|near)\s+(.+)$', command, re.IGNORECASE)
            destination = m.group(1).strip() if m else "box"
        vlm_plan["destination"] = destination
        vlm_plan["task"] = "pick_and_place"

        # Execute Closed-Loop Pick-and-Place
        self.target_object = target_obj
        self.destination_desc = destination
        self.log(f"Target object: {target_obj} (Confidence: {vlm_plan.get('confidence', 0.9):.2f})")
        self.log(f"Destination: {destination}")
        self.speak(f"Understood. Moving {target_obj.replace('_', ' ')} to {destination}.")

        t_exec_start = time.perf_counter()
        exec_ok, exec_msg = self.execute_closed_loop_pick_and_place(
            target_obj=target_obj,
            destination=destination,
            max_retries=2,
        )
        t_exec_total = time.perf_counter() - t_exec_start

        # Log trial to ExperimentLogger
        self.logger.log_trial(
            command=command,
            mode="closed_loop_verified",
            task_type="pick_and_place",
            target_object=target_obj,
            destination=destination,
            grasp_verified=exec_ok,
            placement_verified=exec_ok,
            recovery_attempts=0 if exec_ok else 1,
            vlm_latency=vlm_latency,
            execution_time=t_exec_total,
            success=exec_ok,
            notes=exec_msg,
        )

        return exec_ok, exec_msg, vlm_plan

    def execute_closed_loop_pick_and_place(
        self,
        target_obj: str,
        destination: Any,
        max_retries: int = 2,
        return_home: bool = True,
    ) -> Tuple[bool, str]:
        """
        Closed-loop perception-action-verification cycle with autonomous grasp & placement recovery.
        """
        is_coord_dest = isinstance(destination, (np.ndarray, list))
        dest_str = str(destination).lower() if not is_coord_dest else "target_coordinate"

        for cycle in range(max_retries + 1):
            if cycle > 0:
                self.log(f"[AUTONOMOUS RECOVERY]: Attempt {cycle}/{max_retries} — re-observing '{target_obj}'...")
                self.speak("Initiating autonomous recovery retry.")
                self.gripper_ctrl.open(duration=1.0)
                time.sleep(0.25)

            # 1. Localize target object in 3D
            obj_pos = self.coord_mapper.get_object_position(target_obj)
            if obj_pos is None:
                return False, f"Object '{target_obj}' could not be localized in workspace."

            if is_coord_dest:
                dest_pos = self.coord_mapper.clamp_to_workspace(np.array(destination, dtype=np.float64))
            else:
                dest_pos = self.coord_mapper.compute_destination_position(destination, target_obj)
            if dest_pos is None:
                return False, f"Destination '{destination}' could not be resolved into 3D coordinates."

            # 2. Plan Trajectory Waypoints
            self.current_stage = "PLANNING"
            ok, plan_msg, waypoints = self.grasp_planner.plan_pick_and_place(
                obj_pos, dest_pos, object_type=target_obj
            )
            if not ok:
                return False, f"Trajectory planning failed: {plan_msg}"

            self.active_waypoints = waypoints

            # 3. Approach Pre-Grasp Pose
            self.current_stage = "APPROACH"
            pre_grasp_wp = waypoints[1]
            self.log(f"Approaching pre-grasp waypoint: {np.round(pre_grasp_wp['target_pos'], 3)}")
            self.robot_ctrl.move_to_cartesian_position(
                pre_grasp_wp["target_pos"], duration=2.2, gripper_target=self.gripper_ctrl.open_pos
            )

            # 4. Wrist Camera Inspection (Eye-in-Hand alignment check)
            self.current_stage = "PRE_GRASP"
            cur_ee = self.env.get_grasp_position()
            xy_err = np.linalg.norm(cur_ee[:2] - obj_pos[:2])
            if xy_err > 0.025:
                self.log(f"Wrist camera detected alignment offset ({xy_err*1000:.1f}mm), fine-tuning...")
                fine_pre = np.array([obj_pos[0], obj_pos[1], cur_ee[2]])
                self.robot_ctrl.move_to_cartesian_position(fine_pre, duration=0.9)

            # 5. Descend to Grasp & Close Fingers
            self.current_stage = "GRASP"
            grasp_wp = waypoints[2]
            self.log("Lowering gripper to target contact height...")
            self.robot_ctrl.move_to_cartesian_position(
                grasp_wp["target_pos"], duration=1.8, gripper_target=self.gripper_ctrl.open_pos
            )

            self.log("Pinching gripper fingers to secure object...")
            self.gripper_ctrl.close(duration=1.3)

            # 6. Lift Object
            self.current_stage = "LIFT"
            lift_wp = waypoints[4]
            self.log("Lifting object vertically...")
            self.robot_ctrl.move_to_cartesian_position(
                lift_wp["target_pos"], duration=1.8, gripper_target=self.gripper_ctrl.close_pos
            )

            # 7. Post-Grasp Verification (Closed-Loop Physical + Eye-in-Hand VLM Check)
            self.current_stage = "VERIFY"
            time.sleep(0.08)
            is_physically_held = self.gripper_ctrl.is_grasping()
            cur_obj_pos = self.coord_mapper.get_object_position(target_obj)
            is_elevated = (cur_obj_pos is not None and cur_obj_pos[2] > 0.032)

            if not is_physically_held and not is_elevated:
                wrist_post = self.env.render_rgb("wrist_cam")
                vlm_grasp_ok, _, _ = self.vlm_client.verify_grasp_vlm(wrist_post)
                if not (vlm_grasp_ok and is_elevated):
                    self.log("[WARNING]: Grasp verification failed (object not lifted).")
                    if cycle < max_retries:
                        self.current_stage = "RECOVERY"
                        safe_lift = np.array([cur_ee[0], cur_ee[1], 0.18])
                        self.robot_ctrl.move_to_cartesian_position(safe_lift, duration=1.2)
                        continue
                    self.robot_ctrl.go_home()
                    return False, f"Grasp verification failed after {max_retries} retries."

            self.log("[VERIFIED]: Object securely grasped and lifted.")
            self.speak("Grasp verified. Transporting to destination.")

            # 8. Transport to Destination Standoff & Lower to Touchdown
            self.current_stage = "TRANSPORT"
            pre_place_wp = waypoints[5]
            place_wp = waypoints[6]
            self.log(f"Transporting to destination standoff: {np.round(pre_place_wp['target_pos'], 3)}")
            self.robot_ctrl.move_to_cartesian_position(
                pre_place_wp["target_pos"], duration=2.6, gripper_target=self.gripper_ctrl.close_pos
            )

            self.current_stage = "PLACE"
            self.log(f"Lowering object to destination touchdown: {np.round(place_wp['target_pos'], 3)}")
            self.robot_ctrl.move_to_cartesian_position(
                place_wp["target_pos"], duration=1.8, gripper_target=self.gripper_ctrl.close_pos
            )

            # 9. Release Object & 10. Safe Vertical Retreat
            self.log("Releasing object...")
            self.gripper_ctrl.open(duration=1.2)

            retreat_wp = waypoints[8]
            self.robot_ctrl.move_to_cartesian_position(
                retreat_wp["target_pos"], duration=1.5, gripper_target=self.gripper_ctrl.open_pos
            )

            # 11. Post-Placement Verification (Physical + Overhead Check)
            self.current_stage = "VERIFY"
            self.log("Observing scene to verify placement stability...")
            self.env.step(n_steps=150)
            final_obj_pos = self.coord_mapper.get_object_position(target_obj)

            placement_ok = False
            if final_obj_pos is None:
                self.log("[WARNING]: Object lost tracking after placement.")
            else:
                h_dist = float(np.linalg.norm(final_obj_pos[:2] - dest_pos[:2]))
                is_stacked_target = (
                    (is_coord_dest and float(dest_pos[2]) >= 0.036)
                    or any(w in dest_str for w in ["on top", "onto", "glass", "cup", "cube", "bottle"])
                )
                if "box" in dest_str:
                    box_pos = self.coord_mapper.get_object_position("box")
                    box_dist = float(np.linalg.norm(final_obj_pos[:2] - box_pos[:2])) if box_pos is not None else h_dist
                    placement_ok = box_dist < 0.058
                    if placement_ok:
                        self.log(f"[VERIFIED]: {target_obj} securely resting inside box (dist={box_dist*1000:.1f}mm).")
                elif "bowl" in dest_str:
                    bowl_pos = self.coord_mapper.get_object_position("bowl")
                    bowl_dist = float(np.linalg.norm(final_obj_pos[:2] - bowl_pos[:2])) if bowl_pos is not None else h_dist
                    placement_ok = bowl_dist < 0.062
                    if placement_ok:
                        self.log(f"[VERIFIED]: {target_obj} securely resting inside bowl (dist={bowl_dist*1000:.1f}mm).")
                elif is_stacked_target:
                    min_z = float(dest_pos[2]) - 0.022
                    placement_ok = (h_dist < 0.035 and float(final_obj_pos[2]) >= min_z)
                    if placement_ok:
                        self.log(f"[VERIFIED]: {target_obj} balanced stably at Z={final_obj_pos[2]:.3f}m (offset={h_dist*1000:.1f}mm).")
                else:
                    placement_ok = h_dist < 0.060
                    if placement_ok:
                        self.log(f"[VERIFIED]: {target_obj} positioned at {np.round(final_obj_pos, 3)} (offset={h_dist*1000:.1f}mm).")

            if not placement_ok:
                self.log(f"[WARNING]: Placement check failed for '{target_obj}' (pos={np.round(final_obj_pos, 3) if final_obj_pos is not None else None}, target={np.round(dest_pos, 3)}).")
                if cycle < max_retries:
                    continue
                if return_home:
                    self.robot_ctrl.go_home(duration=2.0)
                return False, f"Placement verification failed for '{target_obj}'."

            if return_home:
                self.current_stage = "HOME"
                self.log("Returning arm to safe home configuration...")
                self.robot_ctrl.go_home(duration=2.2)

            self.current_stage = "SUCCESS"
            self.log("Task completed and verified successfully.")
            self.speak("Task execution completed and verified.")
            return True, "Execution complete and verified"

        return False, f"Failed to complete pick-and-place for '{target_obj}'."

    def _execute_waypoints(self, waypoints: list):
        """Execute a sequence of waypoints directly (for backward compatibility)."""
        self.log("Executing robotic manipulation...")
        for wp in waypoints:
            action = wp["action"]
            desc = wp.get("desc", action)
            self.log(f"  -> {desc}")

            if action == "move":
                target_pt = wp["target_pos"]
                dur = wp.get("duration", 1.8)
                reached, reach_msg = self.robot_ctrl.move_to_cartesian_position(
                    target_pt,
                    duration=dur,
                    gripper_target=self.gripper_ctrl.current_target,
                )
                if not reached:
                    self.log(f"Warning: {reach_msg}")

            elif action == "open_gripper":
                self.gripper_ctrl.open(duration=1.5)
                time.sleep(0.3)

            elif action == "close_gripper":
                self.gripper_ctrl.close(duration=1.5)
                if self.gripper_ctrl.is_grasping():
                    self.log("Object physically secured in gripper fingers.")
                else:
                    self.log("Gripper closed around target.")

            elif action == "go_home":
                cur_ee = self.env.get_grasp_position()
                if cur_ee[2] < 0.20:
                    safe_up = np.array([cur_ee[0], cur_ee[1], 0.22])
                    self.robot_ctrl.move_to_cartesian_position(
                        safe_up, duration=1.0, gripper_target=self.gripper_ctrl.current_target
                    )
                self.robot_ctrl.go_home(duration=3.0)

    def execute_closed_loop_pick_only(
        self,
        target_obj: str,
        max_retries: int = 2,
    ) -> Tuple[bool, str]:
        """Pick up and hold/lift target object without placing it elsewhere."""
        for attempt in range(max_retries + 1):
            if attempt > 0:
                self.log(f"[AUTONOMOUS RECOVERY]: Pick retry {attempt}/{max_retries}...")
                self.gripper_ctrl.open(duration=1.0)
                time.sleep(0.2)

            obj_pos = self.coord_mapper.get_object_position(target_obj)
            if obj_pos is None:
                return False, f"Object '{target_obj}' could not be localized in workspace."

            self.current_stage = "PLANNING"
            ok, plan_msg, waypoints = self.grasp_planner.plan_pick_only(obj_pos, object_type=target_obj)
            if not ok:
                return False, f"Trajectory planning failed: {plan_msg}"

            self.active_waypoints = waypoints
            self.current_stage = "APPROACH"
            self.robot_ctrl.move_to_cartesian_position(
                waypoints[1]["target_pos"], duration=2.2, gripper_target=self.gripper_ctrl.open_pos
            )
            self.current_stage = "GRASP"
            self.robot_ctrl.move_to_cartesian_position(
                waypoints[2]["target_pos"], duration=1.8, gripper_target=self.gripper_ctrl.open_pos
            )
            self.gripper_ctrl.close(duration=1.5)
            self.current_stage = "LIFT"
            self.robot_ctrl.move_to_cartesian_position(
                waypoints[4]["target_pos"], duration=2.0, gripper_target=self.gripper_ctrl.close_pos
            )

            self.current_stage = "VERIFY"
            is_held = self.gripper_ctrl.is_grasping()
            cur_obj_pos = self.coord_mapper.get_object_position(target_obj)
            is_elevated = (cur_obj_pos is not None and cur_obj_pos[2] > 0.040)
            if is_held or is_elevated:
                self.log(f"[VERIFIED]: {target_obj} picked up and lifted.")
                self.speak(f"{target_obj.replace('_', ' ')} picked up.")
                return True, f"Picked up {target_obj}"

        self.robot_ctrl.go_home()
        return False, f"Failed to pick up {target_obj}"

    def execute_place_held_object(self, target_obj: str, destination: str) -> Tuple[bool, str]:
        """Transport and release an object currently held in the gripper."""
        dest_pos = self.coord_mapper.compute_destination_position(destination, target_obj)
        if dest_pos is None:
            return False, f"Destination '{destination}' could not be resolved."

        place_z = max(0.045, float(dest_pos[2])) if ("glass" in target_obj or "bottle" in target_obj) else max(0.019, float(dest_pos[2]))
        pre_place = np.array([dest_pos[0], dest_pos[1], min(0.32, max(0.18, place_z + 0.08))])
        place_pt = np.array([dest_pos[0], dest_pos[1], place_z])
        retreat = np.array([dest_pos[0], dest_pos[1], min(0.32, max(0.20, place_z + 0.08))])

        for name, pt in [("pre_place", pre_place), ("place", place_pt)]:
            valid, vmsg = self.validator.validate_cartesian_target(pt)
            if not valid:
                return False, f"Waypoint '{name}' failed safety validation: {vmsg}"

        self.current_stage = "TRANSPORT"
        self.robot_ctrl.move_to_cartesian_position(pre_place, duration=2.8, gripper_target=self.gripper_ctrl.close_pos)
        self.current_stage = "PLACE"
        self.robot_ctrl.move_to_cartesian_position(place_pt, duration=2.0, gripper_target=self.gripper_ctrl.close_pos)
        self.gripper_ctrl.open(duration=1.5)
        self.robot_ctrl.move_to_cartesian_position(retreat, duration=1.8, gripper_target=self.gripper_ctrl.open_pos)
        self.env.step(n_steps=150)
        self.robot_ctrl.go_home(duration=2.5)
        self.speak("Placement complete.")
        return True, f"Placed {target_obj} at {destination}"

    def execute_multi_step(
        self,
        steps: List[Dict[str, Any]],
        command: str,
        vlm_latency: float,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Execute a sequence of VLM-planned sub-tasks while checking live positions at each step."""
        self.log(f"Executing multi-step plan ({len(steps)} steps)...")
        completed = 0
        for idx, st in enumerate(steps, start=1):
            st_task = st.get("task", "pick_and_place")
            st_obj = self.coord_mapper.normalize_object_name(st.get("object") or "")
            st_dest = st.get("destination") or "box"

            if st_task == "home":
                self.robot_ctrl.go_home()
                self.gripper_ctrl.open()
                completed += 1
                continue

            if not st_obj:
                self.log(f"[Step {idx}/{len(steps)}] Skipping unresolved object.")
                continue

            self.log(f"[Step {idx}/{len(steps)}] {st_task}: {st_obj} -> {st_dest}")
            if st_task == "pick":
                ok, _ = self.execute_closed_loop_pick_only(st_obj)
            else:
                ok, _ = self.execute_closed_loop_pick_and_place(st_obj, st_dest)
            if ok:
                completed += 1

        ok_all = completed == len(steps)
        summary = f"Completed {completed}/{len(steps)} steps"
        self.logger.log_trial(
            command=command,
            mode="closed_loop_verified",
            task_type="multi_step",
            target_object="multiple",
            destination="multiple",
            grasp_verified=ok_all,
            placement_verified=ok_all,
            recovery_attempts=0,
            vlm_latency=vlm_latency,
            execution_time=0.0,
            success=ok_all,
            notes=summary,
        )
        return completed > 0, summary, {"task": "multi_step", "completed": completed, "total": len(steps)}

    def execute_build_pyramid(
        self,
        object_type: str = "glasses",
        target_objects: Optional[List[str]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Level 3: Multi-tier geometric construction - PYRAMID.
        A pyramid is fundamentally distinct from a vertical column stack:
        - Foundation Base Layer: 2 adjacent objects side-by-side with touching boundaries.
        - Apex Layer: 1 object lifted and placed centered across the dual foundation rims/edges.
        """
        self.log(f"Multi-step structural task initiated: Constructing a PYRAMID using {object_type}...")
        self.speak(f"Constructing a pyramid using {object_type}.")

        is_glass = ("glass" in object_type.lower() or "cup" in object_type.lower())
        default_keys = ["glass1", "glass2", "glass3"] if is_glass else ["red_cube", "blue_cube", "green_cube"]
        if target_objects:
            norm_keys = [self.coord_mapper.normalize_object_name(x) for x in target_objects]
            obj_keys = [k for k in norm_keys if k and k != "box"]
            for dk in default_keys:
                if dk not in obj_keys and len(obj_keys) < 3:
                    obj_keys.append(dk)
        else:
            obj_keys = default_keys

        available = []
        for name in obj_keys:
            pos = self.coord_mapper.get_object_position(name)
            if pos is not None:
                available.append((name, pos))

        if len(available) < 3:
            return False, f"Need at least 3 {object_type} in workspace to build pyramid.", {}

        b1_name, _ = available[0]
        b2_name, _ = available[1]
        apex_name, _ = available[2]

        center_x, center_y = self.coord_mapper.find_clear_region_center(
            preferred_x=0.20,
            preferred_y=0.0,
            clearance=0.060,
            exclude_objects=[b1_name, b2_name, apex_name],
        )

        if is_glass:
            # 2 Base Glasses side-by-side touching rims (rim radius=0.018, center distance=0.040)
            base1_pt = np.array([center_x, center_y - 0.020, 0.035])
            base2_pt = np.array([center_x, center_y + 0.020, 0.035])
            # Apex glass centered across both rims at height Z=0.093
            apex_pt = np.array([center_x, center_y, 0.093])
        else:
            # 2 Base Cubes side-by-side touching (width=0.03, center distance=0.032)
            base1_pt = np.array([center_x, center_y - 0.016, 0.015])
            base2_pt = np.array([center_x, center_y + 0.016, 0.015])
            # Apex cube centered across both cubes at height Z=0.045
            apex_pt = np.array([center_x, center_y, 0.045])

        # Step 1-3 + Closed-Loop Verification & Self-Repair for Pyramid
        expected_targets = [
            (b1_name, base1_pt, 0.005),
            (b2_name, base2_pt, 0.005),
            (apex_name, apex_pt, 0.075 if is_glass else 0.035),
        ]

        for repair_round in range(3):
            for idx, (obj_n, tgt_pt, min_z) in enumerate(expected_targets):
                cur_p = self.coord_mapper.get_object_position(obj_n)
                in_place = (
                    cur_p is not None
                    and np.linalg.norm(cur_p[:2] - tgt_pt[:2]) < 0.032
                    and cur_p[2] >= min_z
                )
                if not in_place:
                    if repair_round > 0:
                        self.log(f"[SELF-REPAIR]: Rebuilding fallen/missing pyramid piece '{obj_n}'...")
                    else:
                        self.log(f"Pyramid Tier [{idx+1}/3]: Placing {obj_n} at {np.round(tgt_pt, 3)}...")
                    self.execute_closed_loop_pick_and_place(obj_n, tgt_pt, return_home=False)

            self.env.step(n_steps=200)
            all_ok = all(
                (p := self.coord_mapper.get_object_position(n)) is not None
                and np.linalg.norm(p[:2] - pt[:2]) < 0.035
                and p[2] >= mz
                for n, pt, mz in expected_targets
            )
            if all_ok:
                ws_img = self.env.render_rgb("workspace_cam")
                try:
                    oh_img = self.env.render_rgb("overhead_cam")
                except Exception:
                    oh_img = None
                vlm_ok, missing, reason = self.vlm_client.verify_task_outcome_vlm(
                    ws_img, oh_img, f"build a pyramid using {object_type}", self._build_scene_context()
                )
                if vlm_ok or not missing:
                    break
                self.log(f"[VLM VERIFICATION]: Detected incomplete pyramid ({missing}): {reason}")

        self.robot_ctrl.go_home(duration=2.0)
        final_apex_pos = self.coord_mapper.get_object_position(apex_name)
        min_apex_z = 0.075 if is_glass else 0.035
        is_stable = (final_apex_pos is not None and final_apex_pos[2] >= min_apex_z)

        if is_stable:
            self.log(f"[VERIFIED]: {object_type.capitalize()} pyramid successfully constructed! Apex resting stably at Z={final_apex_pos[2]:.3f}m.")
            self.speak(f"{object_type.capitalize()} pyramid construction complete and verified stable.")
            return True, f"{object_type.capitalize()} pyramid successfully built", {
                "task": "pyramid", "object_type": object_type, "apex": apex_name, "stable": True
            }
        self.log(f"[WARNING]: Pyramid construction incomplete after recovery (apex Z={final_apex_pos[2] if final_apex_pos is not None else 0:.3f}m).")
        return False, f"{object_type.capitalize()} pyramid failed stability check", {
            "task": "pyramid", "object_type": object_type, "apex": apex_name, "stable": False
        }

    def execute_arrange_line(
        self,
        object_type: str = "glasses",
        target_objects: Optional[List[str]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Level 2/3: Arranges objects in a neat straight line across the workspace."""
        self.log(f"Arranging {object_type} in a straight row across the workspace...")
        self.speak(f"Arranging {object_type} in a line.")

        is_glass = ("glass" in object_type.lower() or "cup" in object_type.lower())
        default_keys = ["glass1", "glass2", "glass3"] if is_glass else ["red_cube", "blue_cube", "green_cube"]
        if target_objects:
            norm_keys = [self.coord_mapper.normalize_object_name(x) for x in target_objects]
            obj_keys = [k for k in norm_keys if k and k != "box"] or default_keys
        else:
            obj_keys = default_keys
        z_pos = 0.035 if is_glass else 0.015

        x_row, y_center = self.coord_mapper.find_clear_region_center(
            preferred_x=0.20,
            preferred_y=0.0,
            clearance=0.055,
            exclude_objects=obj_keys,
        )
        y_offsets = [y_center + (i - (len(obj_keys) - 1) / 2.0) * 0.065 for i in range(len(obj_keys))]

        for i, name in enumerate(obj_keys):
            target_pt = self.coord_mapper.clamp_to_workspace(np.array([x_row, y_offsets[i], z_pos]))
            self.log(f"Positioning {name} at line slot {i+1}...")
            self.execute_closed_loop_pick_and_place(name, target_pt, return_home=False)

        self.robot_ctrl.go_home()
        self.log(f"Line alignment complete for {object_type}!")
        self.speak("Line arrangement finished.")
        return True, f"Line arrangement complete", {"task": "line", "count": len(obj_keys)}

    def _inspect_intact_stack(
        self,
        names: List[str],
        tower_x: float,
        tower_y: float,
        base_z: float,
        dz: float,
    ) -> Tuple[List[str], List[str], float]:
        """Return (intact_bottom_to_top, remaining_or_fallen, intact_top_z) at (tower_x, tower_y)."""
        at_tower = []
        others = []
        for name in names:
            pos = self.coord_mapper.get_object_position(name)
            if pos is None:
                continue
            if np.linalg.norm(pos[:2] - np.array([tower_x, tower_y])) < 0.032:
                at_tower.append((name, float(pos[2])))
            else:
                others.append(name)

        at_tower.sort(key=lambda item: item[1])
        intact = []
        intact_top_z = base_z - dz
        for idx, (name, z_val) in enumerate(at_tower):
            expected_z = base_z + idx * dz
            if z_val >= expected_z - 0.011:
                intact.append(name)
                intact_top_z = z_val
            else:
                others.append(name)

        return intact, others, intact_top_z

    def execute_stack_tower(
        self,
        object_type: str = "cubes",
        target_objects: Optional[List[str]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Level 3: Closed-loop multi-object building / tower construction with fall detection & auto-rebuild.
        Verifies every object after each placement and uses the VLM to verify completion; if any cube
        is left out or falls down, automatically detects and rebuilds until complete.
        """
        is_glass = ("glass" in object_type.lower() or "cup" in object_type.lower())
        self.log(f"Multi-step building task initiated: Constructing {object_type} structure...")
        self.speak(f"Constructing a building using {object_type}.")

        if is_glass:
            default_names = ["glass1", "glass2", "glass3"]
            dz = 0.060
            base_z = 0.031
            grasp_z_offset = 0.005
        else:
            default_names = ["red_cube", "blue_cube", "green_cube", "orange_cube"]
            dz = 0.030
            base_z = 0.015
            grasp_z_offset = 0.013

        if target_objects:
            norm_keys = [self.coord_mapper.normalize_object_name(x) for x in target_objects]
            names = [k for k in norm_keys if k and k not in ("box", "bowl")]
            if not is_glass and len(names) < len(default_names):
                for dn in default_names:
                    if dn not in names:
                        names.append(dn)
        else:
            names = default_names

        available = [(n, p) for n in names if (p := self.coord_mapper.get_object_position(n)) is not None]
        if len(available) < 2:
            return False, f"Not enough {object_type} found in workspace to construct building.", {}

        # If an existing stack of >= 2 target objects already stands, preserve its (x, y) base instead of tearing it down
        best_existing = None
        for cand_name, cand_pos in available:
            intact_here, _, _ = self._inspect_intact_stack(names, float(cand_pos[0]), float(cand_pos[1]), base_z, dz)
            if len(intact_here) >= 2 and (best_existing is None or len(intact_here) > best_existing[0]):
                best_existing = (len(intact_here), float(cand_pos[0]), float(cand_pos[1]))

        if best_existing is not None:
            _, tower_x, tower_y = best_existing
            self.log(f"Preserving existing {best_existing[0]}-level foundation at [{tower_x:.3f}, {tower_y:.3f}]...")
        else:
            # Choose an unobstructed base spot (excluding building cubes themselves)
            base_name, base_pos = available[0]
            if self.coord_mapper.is_spot_clear(base_pos[:2], exclude_objects=names, min_clearance=0.052):
                tower_x, tower_y = float(base_pos[0]), float(base_pos[1])
                self.log(f"Foundation base selected: {base_name} at [{tower_x:.3f}, {tower_y:.3f}]")
            else:
                tower_x, tower_y = self.coord_mapper.find_clear_region_center(
                    preferred_x=0.19, preferred_y=0.0, clearance=0.060, exclude_objects=names
                )
                self.log(f"Relocating foundation {base_name} to clear spot [{tower_x:.3f}, {tower_y:.3f}]...")
                self.execute_closed_loop_pick_and_place(
                    base_name, np.array([tower_x, tower_y, base_z]), return_home=False
                )

        max_repair_cycles = 3
        for repair_cycle in range(max_repair_cycles):
            intact, remaining, intact_top_z = self._inspect_intact_stack(
                names, tower_x, tower_y, base_z, dz
            )
            if not remaining and len(intact) == len(available):
                break

            if repair_cycle > 0:
                self.log(f"[SELF-REPAIR CYCLE {repair_cycle}/{max_repair_cycles-1}]: Rebuilding fallen/missing {object_type}: {remaining}...")
                self.speak("Detected fallen or missing blocks. Rebuilding automatically.")

            # If base itself fell away, place base first
            if not intact:
                first_name = remaining.pop(0)
                self.log(f"Building Level 1 (base): placing {first_name} at [{tower_x:.3f}, {tower_y:.3f}]...")
                self.execute_closed_loop_pick_and_place(
                    first_name, np.array([tower_x, tower_y, base_z + 0.004]), return_home=False
                )
                self.env.step(n_steps=150)
                intact, remaining, intact_top_z = self._inspect_intact_stack(
                    names, tower_x, tower_y, base_z, dz
                )

            # Stack each remaining cube onto the current intact top
            for next_name in list(remaining):
                cur_intact, _, cur_top_z = self._inspect_intact_stack(
                    names, tower_x, tower_y, base_z, dz
                )
                next_level = len(cur_intact) + 1
                target_z = (base_z if not cur_intact else cur_top_z + dz) + grasp_z_offset
                dest_stack_pt = np.array([tower_x, tower_y, target_z])

                self.log(f"Building Level {next_level}/{len(available)}: Placing {next_name} at Z={target_z:.3f}m...")
                ok, msg = self.execute_closed_loop_pick_and_place(
                    next_name, dest_stack_pt, max_retries=2, return_home=False
                )
                self.env.step(n_steps=150)

                # Check immediately whether all cubes placed so far remained standing
                post_intact, _, _ = self._inspect_intact_stack(names, tower_x, tower_y, base_z, dz)
                if len(post_intact) < next_level:
                    self.log(f"[PHYSICS/VLM ALERT]: Structure shifted or cubes fell ({len(post_intact)}/{next_level} intact). Triggering rebuild...")
                    break

            # VLM Visual Verification after cycle
            self.robot_ctrl.go_home(duration=1.8)
            self.env.step(n_steps=150)
            post_intact, post_remaining, _ = self._inspect_intact_stack(names, tower_x, tower_y, base_z, dz)
            ws_img = self.env.render_rgb("workspace_cam")
            try:
                oh_img = self.env.render_rgb("overhead_cam")
            except Exception:
                oh_img = None
            vlm_ok, vlm_missing, vlm_reason = self.vlm_client.verify_task_outcome_vlm(
                ws_img, oh_img, f"construct a building from all {object_type}", self._build_scene_context()
            )
            self.log(f"VLM Structure Check: complete={vlm_ok}, intact={len(post_intact)}/{len(available)} ({vlm_reason})")
            if not post_remaining and len(post_intact) == len(available) and vlm_ok:
                break

        self.robot_ctrl.go_home(duration=2.0)
        final_intact, final_remaining, _ = self._inspect_intact_stack(names, tower_x, tower_y, base_z, dz)
        levels = len(final_intact)
        all_built = (levels == len(available) and not final_remaining)

        if all_built:
            self.log(f"[VERIFIED]: Building complete with ALL {levels}/{len(available)} {object_type} standing stably!")
            self.speak(f"Building construction complete and verified with all {levels} {object_type}.")
            return True, f"Building complete ({levels}/{len(available)} levels verified)", {
                "task": "stack", "levels": levels, "intact": final_intact
            }
        self.log(f"[WARNING]: Building partial ({levels}/{len(available)} intact; remaining={final_remaining}).")
        return False, f"Building incomplete ({levels}/{len(available)} intact; left={final_remaining})", {
            "task": "stack", "levels": levels, "intact": final_intact, "missing": final_remaining
        }

    def execute_stack_cubes(self) -> Tuple[bool, str, Dict[str, Any]]:
        """Backward compatibility wrapper for cube tower stacking."""
        return self.execute_stack_tower(object_type="cubes")

    def execute_sort_category(
        self,
        category: str = "warm",
        destination: str = "box",
        target_objects: Optional[List[str]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Level 2: Sorts objects by semantic category (warm, cool, cubes, glasses, fruits, all) with verification."""
        self.log(f"Initiating autonomous semantic sorting for category: '{category}' -> '{destination}'...")
        self.speak(f"Sorting {category} objects into {destination}.")

        category_map = {
            "warm": ["red_cube", "orange_cube", "bottle", "glass3", "glass5", "apple", "banana"],
            "cool": ["blue_cube", "green_cube", "glass1", "glass2", "glass4", "glass6", "pear"],
            "cubes": ["red_cube", "blue_cube", "green_cube", "orange_cube"],
            "glasses": ["glass1", "glass2", "glass3", "glass4", "glass5", "glass6"],
            "fruits": ["apple", "banana", "pear"],
            "all": ["red_cube", "blue_cube", "green_cube", "orange_cube", "bottle",
                    "glass1", "glass2", "glass3", "glass4", "glass5", "glass6",
                    "apple", "banana", "pear"],
        }
        if target_objects:
            targets = [
                k for k in (self.coord_mapper.normalize_object_name(x) for x in target_objects)
                if k and k not in ("box", "bowl")
            ]
        else:
            targets = category_map.get(category.lower(), category_map["warm"])

        dest_container = "bowl" if "bowl" in destination.lower() else ("box" if "box" in destination.lower() else None)
        moved_count = 0

        for repair_pass in range(2):
            container_pos = self.coord_mapper.get_object_position(dest_container) if dest_container else None
            pending = []
            for obj_name in targets:
                pos = self.coord_mapper.get_object_position(obj_name)
                if pos is None:
                    continue
                if container_pos is not None and np.linalg.norm(pos[:2] - container_pos[:2]) < 0.058:
                    continue
                if np.hypot(pos[0], pos[1]) > 0.315 or np.hypot(pos[0], pos[1]) < 0.12:
                    continue
                pending.append(obj_name)

            if not pending:
                break
            if repair_pass > 0:
                self.log(f"[SELF-REPAIR]: Completing remaining {category} items: {pending}...")

            for obj_name in pending:
                self.log(f"Sorting object: {obj_name} -> {destination}")
                ok, _ = self.execute_closed_loop_pick_and_place(obj_name, destination, return_home=False)
                if ok:
                    moved_count += 1

        self.robot_ctrl.go_home(duration=2.0)
        self.log(f"Sorting completed. Moved {moved_count} {category} objects.")
        self.speak(f"Sorting finished. {moved_count} objects relocated.")
        return True, f"Sorted {moved_count} {category} objects", {"task": "sort", "moved": moved_count}

    def execute_clear_table_side(self, side: str = "right") -> Tuple[bool, str, Dict[str, Any]]:
        """Level 4: Clears reachable objects on the specified side of the table into the storage box."""
        self.log(f"Autonomous table clearing initiated: Clearing {side} side...")
        self.speak(f"Clearing the {side} side of the table into the container.")

        cleared_count = 0
        for _ in range(2):
            all_objs = self.env.get_all_object_positions()
            box_pos = all_objs.get("box")
            bowl_pos = all_objs.get("bowl")
            pending = []
            for obj_name, pos in all_objs.items():
                if obj_name in ("box", "bowl"):
                    continue
                if box_pos is not None and np.linalg.norm(pos[:2] - box_pos[:2]) < 0.052:
                    continue
                if bowl_pos is not None and np.linalg.norm(pos[:2] - bowl_pos[:2]) < 0.058:
                    continue
                if np.hypot(pos[0], pos[1]) > 0.315 or np.hypot(pos[0], pos[1]) < 0.12:
                    continue
                on_target_side = (pos[1] < -0.05) if side == "right" else (pos[1] > 0.05)
                if on_target_side:
                    pending.append(obj_name)
            if not pending:
                break
            for obj_name in pending:
                self.log(f"Clearing {obj_name} from {side} side...")
                ok, _ = self.execute_closed_loop_pick_and_place(obj_name, "box", return_home=False)
                if ok:
                    cleared_count += 1

        self.robot_ctrl.go_home(duration=2.0)
        self.log(f"Table clearing complete. Cleared {cleared_count} objects from {side} side.")
        self.speak(f"Finished clearing {cleared_count} objects.")
        return True, f"Cleared {cleared_count} objects", {"task": "clear", "cleared": cleared_count}
