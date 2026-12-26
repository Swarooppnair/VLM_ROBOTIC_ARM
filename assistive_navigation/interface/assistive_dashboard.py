"""
Smart Glasses Research Dashboard for Project SIGHT.
Split-screen visual interface featuring:
  - Third-Person Architectural Top-Down Navigation View
  - First-Person Smart Glasses AR Camera Feed
  - Colorized Metric Depth Heatmap
  - Real-Time Navigation Telemetry (Coordinates, Heading, Hazard Clearance)
  - Live Priority Audio Transcript Log
  - Multi-Modal Control Panel (Speech/Text Commands, Room Switcher, Quick Actions)
"""

import sys
import os
import math
import time
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import numpy as np
from PIL import Image, ImageTk
import cv2

from assistive_navigation.simulation.indoor_environment import IndoorSimulationEnvironment
from assistive_navigation.perception.hazard_detector import HazardDetector
from assistive_navigation.navigation.path_planner import PathPlanner
from assistive_navigation.navigation.guidance_generator import GuidanceGenerator
from assistive_navigation.accessibility.object_finder import ObjectFinder
from assistive_navigation.accessibility.ocr_reader import OCRReader
from assistive_navigation.accessibility.voice_guidance import VoiceGuidanceSystem
from assistive_navigation.intelligence.assistive_reasoner import AssistiveReasoner
from assistive_navigation.interface.camera_overlay import CameraOverlayRenderer


class AssistiveNavigationDashboard:
    """Integrated research dashboard for Project SIGHT."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Project SIGHT — AI Smart Glasses Assistive Navigation Platform")
        self.root.geometry("1480x920")
        self.root.minsize(1280, 800)
        self.root.configure(bg="#1e1e24")

        # Initialize Simulation Engine and Subsystems
        self.env = IndoorSimulationEnvironment()
        self.voice = VoiceGuidanceSystem(enabled=True)
        self.reasoner = AssistiveReasoner()
        self.hazard_detector = HazardDetector()
        self.object_finder = ObjectFinder()
        self.ocr_reader = OCRReader(self.reasoner.qwen_client)
        self.path_planner = PathPlanner(self.env.rooms, self.env.doors)

        # Navigation State
        self.active_waypoints: list = []
        self.active_destination_name: str = "None"
        self.current_nav_instruction: dict = {}
        self.latest_ocr_items: list = []
        self.ar_overlays_enabled: bool = True

        # Build GUI Layout
        self._build_styles()
        self._build_ui()

        # Welcome Announcement
        self.voice.speak_description("Project SIGHT Smart Glasses initialized. Ready in the Living Room.")

        # Start Refresh Loop
        self._refresh_simulation_view()

    def _build_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background="#1e1e24", foreground="#ffffff")
        style.configure("TLabel", background="#1e1e24", foreground="#e0e0e0", font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Segoe UI", 12, "bold"), foreground="#4fc3f7")
        style.configure("Title.TLabel", font=("Segoe UI", 15, "bold"), foreground="#00e676")
        style.configure("TButton", font=("Segoe UI", 10), background="#2d2d38", foreground="#ffffff")
        style.map("TButton", background=[("active", "#3f51b5"), ("pressed", "#303f9f")])

    def _build_ui(self):
        # Top Header Bar
        header_frame = tk.Frame(self.root, bg="#14141a", height=50)
        header_frame.pack(fill=tk.X, side=tk.TOP, padx=10, pady=(6, 2))

        title_lbl = tk.Label(
            header_frame,
            text="PROJECT SIGHT: Spatial Intelligence and Guidance with Hybrid VLMs",
            font=("Segoe UI", 13, "bold"),
            fg="#00e676",
            bg="#14141a"
        )
        title_lbl.pack(side=tk.LEFT, padx=15, pady=8)

        self.status_pill = tk.Label(
            header_frame,
            text="STATUS: ACTIVE | VLM: QWEN2.5-VL LOCAL",
            font=("Segoe UI", 10, "bold"),
            fg="#81c784",
            bg="#263238",
            padx=10,
            pady=4
        )
        self.status_pill.pack(side=tk.RIGHT, padx=15, pady=8)

        # Main Central Split Pane
        main_split = tk.Frame(self.root, bg="#1e1e24")
        main_split.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Left Column: Third-Person Architectural Map + Colorized Depth
        left_col = tk.Frame(main_split, bg="#1e1e24", width=560)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 6))

        # Top-Down Map Pane
        map_card = tk.LabelFrame(left_col, text=" Architectural Top-Down View (Third-Person) ", font=("Segoe UI", 10, "bold"), fg="#4fc3f7", bg="#252530", bd=2)
        map_card.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.map_canvas = tk.Label(map_card, bg="#111115")
        self.map_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Depth Camera Pane
        depth_card = tk.LabelFrame(left_col, text=" Metric Depth Heatmap (TURBO Sensor) ", font=("Segoe UI", 10, "bold"), fg="#ffb74d", bg="#252530", bd=2)
        depth_card.pack(fill=tk.BOTH, expand=False, pady=0)
        self.depth_canvas = tk.Label(depth_card, bg="#111115", height=190)
        self.depth_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Right Column: Smart Glasses First-Person View + Controls & Telemetry
        right_col = tk.Frame(main_split, bg="#1e1e24")
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # First-Person AR Camera View
        glasses_card = tk.LabelFrame(right_col, text=" Smart Glasses Wearer Camera (First-Person AR HUD) ", font=("Segoe UI", 10, "bold"), fg="#00e676", bg="#252530", bd=2)
        glasses_card.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.glasses_canvas = tk.Label(glasses_card, bg="#111115")
        self.glasses_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Bottom Row of Right Column: Split between Telemetry/Transcript and Controls
        bottom_row = tk.Frame(right_col, bg="#1e1e24", height=320)
        bottom_row.pack(fill=tk.X, expand=False)

        # Telemetry & Audio Transcript Log
        telemetry_card = tk.LabelFrame(bottom_row, text=" Live Telemetry & Audio Transcript ", font=("Segoe UI", 10, "bold"), fg="#81c784", bg="#252530", bd=2, width=460)
        telemetry_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        # Real-time metric strip
        self.telemetry_strip = tk.Label(
            telemetry_card,
            text="Room: Living Room | Pos: [2.50, 2.50] | Yaw: 0 deg | Clearance: 3.2m | Hazards: 0",
            font=("Consolas", 10),
            fg="#e0f7fa",
            bg="#1b2838",
            padx=8,
            pady=4,
            anchor="w"
        )
        self.telemetry_strip.pack(fill=tk.X, padx=4, pady=4)

        # Voice Transcript Box
        self.transcript_text = scrolledtext.ScrolledText(
            telemetry_card,
            font=("Segoe UI", 9),
            bg="#14141a",
            fg="#eceff1",
            height=8,
            wrap=tk.WORD,
            bd=0
        )
        self.transcript_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))
        self.transcript_text.tag_config("CRITICAL", foreground="#ff5252", font=("Segoe UI", 9, "bold"))
        self.transcript_text.tag_config("GUIDANCE", foreground="#4fc3f7")
        self.transcript_text.tag_config("DESCRIPTION", foreground="#81c784")
        self.transcript_text.tag_config("OCR", foreground="#ffd54f")

        # Interactive Control Panel
        control_card = tk.LabelFrame(bottom_row, text=" Assistant Controls & Natural Language Input ", font=("Segoe UI", 10, "bold"), fg="#ab47bc", bg="#252530", bd=2, width=420)
        control_card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)

        # Command Input Field
        input_box_frame = tk.Frame(control_card, bg="#252530")
        input_box_frame.pack(fill=tk.X, padx=8, pady=(8, 4))

        self.cmd_entry = tk.Entry(input_box_frame, font=("Segoe UI", 11), bg="#14141a", fg="#ffffff", insertbackground="#ffffff")
        self.cmd_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
        self.cmd_entry.bind("<Return>", lambda e: self.on_submit_command())

        send_btn = tk.Button(input_box_frame, text="Ask VLM", bg="#2e7d32", fg="#ffffff", font=("Segoe UI", 10, "bold"), command=self.on_submit_command)
        send_btn.pack(side=tk.RIGHT, ipadx=10, ipady=3)

        # Quick Assistant Action Buttons
        quick_frame = tk.Frame(control_card, bg="#252530")
        quick_frame.pack(fill=tk.X, padx=8, pady=4)

        b_path = tk.Button(quick_frame, text="Check Path Safety", bg="#37474f", fg="#ffffff", command=lambda: self.execute_natural_command("Is there an obstacle in front of me?"))
        b_path.grid(row=0, column=0, padx=2, pady=2, sticky="ew")

        b_chair = tk.Button(quick_frame, text="Find Empty Chair", bg="#37474f", fg="#ffffff", command=lambda: self.execute_natural_command("Find an empty chair"))
        b_chair.grid(row=0, column=1, padx=2, pady=2, sticky="ew")

        b_med = tk.Button(quick_frame, text="Find Medicine", bg="#37474f", fg="#ffffff", command=lambda: self.execute_natural_command("Where is my medicine bottle?"))
        b_med.grid(row=1, column=0, padx=2, pady=2, sticky="ew")

        b_ocr = tk.Button(quick_frame, text="Read Sign / OCR", bg="#37474f", fg="#ffffff", command=lambda: self.execute_natural_command("Read the sign in front of me"))
        b_ocr.grid(row=1, column=1, padx=2, pady=2, sticky="ew")

        b_desc = tk.Button(quick_frame, text="Describe Scene", bg="#37474f", fg="#ffffff", command=lambda: self.execute_natural_command("Describe what you see in front of me"))
        b_desc.grid(row=2, column=0, columnspan=2, padx=2, pady=2, sticky="ew")
        quick_frame.columnconfigure(0, weight=1)
        quick_frame.columnconfigure(1, weight=1)

        # Room Switcher & Locomotion Buttons
        nav_controls_frame = tk.Frame(control_card, bg="#252530")
        nav_controls_frame.pack(fill=tk.X, padx=8, pady=(4, 8))

        room_lbl = tk.Label(nav_controls_frame, text="Teleport Room:", font=("Segoe UI", 9, "bold"), fg="#90a4ae", bg="#252530")
        room_lbl.grid(row=0, column=0, sticky="w", pady=2)

        self.room_combo = ttk.Combobox(nav_controls_frame, values=["living_room", "kitchen", "corridor", "bedroom", "office"], state="readonly", width=14)
        self.room_combo.set("living_room")
        self.room_combo.grid(row=0, column=1, padx=4, pady=2)
        self.room_combo.bind("<<ComboboxSelected>>", self.on_room_selected)

        # Locomotion Arrow Buttons
        arrows_frame = tk.Frame(nav_controls_frame, bg="#252530")
        arrows_frame.grid(row=1, column=0, columnspan=2, pady=(6, 2))

        btn_fwd = tk.Button(arrows_frame, text="Forward (0.5m)", bg="#1e88e5", fg="#ffffff", width=14, command=lambda: self.step_avatar("move_ahead", distance=0.5))
        btn_fwd.grid(row=0, column=1, padx=2, pady=2)

        btn_left = tk.Button(arrows_frame, text="< Turn 30 deg", bg="#1565c0", fg="#ffffff", width=12, command=lambda: self.step_avatar("rotate_left", degrees=30.0))
        btn_left.grid(row=1, column=0, padx=2, pady=2)

        btn_back = tk.Button(arrows_frame, text="Back (0.5m)", bg="#1e88e5", fg="#ffffff", width=14, command=lambda: self.step_avatar("move_back", distance=0.5))
        btn_back.grid(row=1, column=1, padx=2, pady=2)

        btn_right = tk.Button(arrows_frame, text="Turn 30 deg >", bg="#1565c0", fg="#ffffff", width=12, command=lambda: self.step_avatar("rotate_right", degrees=30.0))
        btn_right.grid(row=1, column=2, padx=2, pady=2)

    def on_room_selected(self, event=None):
        rm = self.room_combo.get()
        self.env.teleport_to_room(rm)
        self.active_waypoints = []
        self.current_nav_instruction = {}
        self.voice.speak_description(f"Entered the {rm.replace('_', ' ').title()}.")
        self._refresh_simulation_view()

    def step_avatar(self, action: str, **kwargs):
        """Steps avatar and updates all dashboard views."""
        event = self.env.step(action, **kwargs)

        if event.get("collision"):
            c_info = event.get("collision_info", {})
            self.voice.speak_critical(f"STOP! {c_info.get('message', 'Collision detected!')}")

        # Check for immediate critical hazards in view
        hazards = self.hazard_detector.assess_hazards(self.env.last_visible_objects, event.get("spatial_analysis"))
        if hazards["has_critical"]:
            crit = hazards["primary_hazard"]
            self.voice.speak_critical(crit["warning_message"])

        # Check waypoint progression if actively navigating
        if self.active_waypoints:
            curr_pos = self.env.avatar.position.tolist()
            curr_yaw = self.env.avatar.yaw
            next_target = self.active_waypoints[0]
            step_guide = GuidanceGenerator.get_step_instruction(curr_pos, curr_yaw, next_target)
            self.current_nav_instruction = step_guide

            if step_guide["action_type"] == "arrived":
                self.active_waypoints.pop(0)
                if not self.active_waypoints:
                    self.voice.speak_guidance(f"You have arrived at the {self.active_destination_name}!")
                    self.env.active_nav_path = []
                    self.current_nav_instruction = {}
                else:
                    self.voice.speak_guidance("Waypoint reached. Continuing along path.")
            else:
                self.voice.speak_guidance(step_guide["spoken_instruction"])

        self._refresh_simulation_view()

    def on_submit_command(self):
        cmd = self.cmd_entry.get().strip()
        if not cmd:
            return
        self.cmd_entry.delete(0, tk.END)
        threading.Thread(target=self.execute_natural_command, args=(cmd,), daemon=True).start()

    def execute_natural_command(self, cmd: str):
        """Processes natural language command using AssistiveReasoner and VLM."""
        self.voice.speak(f"Processing request: '{cmd}'", priority=2)

        # Call reasoner
        res = self.reasoner.process_command(
            cmd,
            self.env.last_rgb,
            self.env.last_depth,
            self.env.last_visible_objects,
            self.env.get_current_room_id()
        )

        intent = res.get("intent")
        meta = res.get("metadata", {})

        # If navigate_to_room, initiate autonomous waypoint path
        if intent == "navigate_to_room":
            target_rm = meta.get("target_room", "kitchen")
            self.active_destination_name = target_rm.replace('_', ' ').title()
            start_pos = self.env.avatar.position.tolist()
            self.active_waypoints = self.path_planner.plan_path(start_pos, target_rm)
            self.env.active_nav_path = self.active_waypoints

            if len(self.active_waypoints) > 1:
                # Remove starting point
                self.active_waypoints = self.active_waypoints[1:]

            curr_yaw = self.env.avatar.yaw
            if self.active_waypoints:
                step_guide = GuidanceGenerator.get_step_instruction(start_pos, curr_yaw, self.active_waypoints[0])
                self.current_nav_instruction = step_guide
                spoken = f"Navigating to {self.active_destination_name}. {step_guide['spoken_instruction']}"
                self.voice.speak_guidance(spoken)
            else:
                self.voice.speak_guidance(f"You are already inside the {self.active_destination_name}.")

        elif intent == "read_text":
            ocr_items = self.ocr_reader.read_signs_and_labels(self.env.last_visible_objects, self.env.last_rgb)
            self.latest_ocr_items = ocr_items
            if ocr_items:
                self.voice.speak_ocr(ocr_items[0]["spoken_text"])
            else:
                self.voice.speak_ocr(res.get("voice_announcement", "No text detected."))

        elif intent == "find_object":
            if meta.get("found"):
                self.voice.speak_guidance(res.get("voice_announcement"))
            else:
                self.voice.speak_guidance(res.get("voice_announcement"))

        elif intent == "check_path":
            if res.get("has_critical_hazard"):
                self.voice.speak_critical(res.get("voice_announcement"))
            else:
                self.voice.speak_guidance(res.get("voice_announcement"))

        else:
            self.voice.speak_description(res.get("voice_announcement"))

        self.root.after(0, self._refresh_simulation_view)

    def _refresh_simulation_view(self):
        """Refreshes canvases, telemetry, and AR overlays."""
        # 1. Render Top-Down Map
        map_bgr = self.env.render_topdown_map(img_width=520, img_height=380)
        map_rgb = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2RGB)
        map_pil = Image.fromarray(map_rgb)
        self._map_tk = ImageTk.PhotoImage(map_pil)
        self.map_canvas.configure(image=self._map_tk)

        # 2. Render Metric Depth Heatmap
        depth_bgr = self.env.depth_processor.colorize_depth(self.env.last_depth)
        depth_rgb = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)
        depth_resized = cv2.resize(depth_rgb, (520, 180))
        depth_pil = Image.fromarray(depth_resized)
        self._depth_tk = ImageTk.PhotoImage(depth_pil)
        self.depth_canvas.configure(image=self._depth_tk)

        # 3. Render First-Person AR HUD
        hazards = self.hazard_detector.assess_hazards(self.env.last_visible_objects)
        spatial = self.env.depth_processor.analyze_spatial_sectors(self.env.last_depth)
        clearance = spatial.get("corridor_clearance_m", 3.0)

        glasses_bgr = CameraOverlayRenderer.render_overlay(
            base_rgb=self.env.last_rgb,
            visible_objects=self.env.last_visible_objects,
            nav_guidance=self.current_nav_instruction if self.active_waypoints else None,
            primary_hazard=hazards.get("primary_hazard"),
            ocr_items=self.latest_ocr_items,
            heading_yaw=self.env.avatar.yaw,
            room_name=self.env.get_current_room_id().replace('_', ' ').title(),
            nearest_clearance=clearance
        )
        glasses_rgb = cv2.cvtColor(glasses_bgr, cv2.COLOR_BGR2RGB)
        glasses_resized = cv2.resize(glasses_rgb, (680, 480))
        glasses_pil = Image.fromarray(glasses_resized)
        self._glasses_tk = ImageTk.PhotoImage(glasses_pil)
        self.glasses_canvas.configure(image=self._glasses_tk)

        # 4. Update Telemetry Strip
        pos = self.env.avatar.position
        rm = self.env.get_current_room_id().replace('_', ' ').title()
        n_crit = hazards.get("critical_count", 0)
        n_warn = hazards.get("warning_count", 0)
        tele_str = f"ROOM: {rm:<12} | POS: [{pos[0]:.2f}, {pos[1]:.2f}] | HDG: {int(self.env.avatar.yaw):>3} deg | CLEARANCE: {clearance:.2f}m | HAZARDS: {n_crit} Crit, {n_warn} Warn"
        self.telemetry_strip.configure(text=tele_str)

        # 5. Update Audio Transcript Log
        self.transcript_text.delete("1.0", tk.END)
        for log in self.voice.get_latest_transcripts(15):
            tag = log["priority_label"]
            self.transcript_text.insert(tk.END, f"[{log['timestamp']}] ", "time")
            self.transcript_text.insert(tk.END, f"[{tag}] ", tag)
            self.transcript_text.insert(tk.END, f"{log['message']}\n")
        self.transcript_text.see(tk.END)


def launch_assistive_dashboard():
    """Launches the Project SIGHT Smart Glasses GUI."""
    root = tk.Tk()
    app = AssistiveNavigationDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    launch_assistive_dashboard()

