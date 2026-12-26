"""
Scene definitions and layout for Project SIGHT Assistive Navigation.
Provides rich indoor environments: Living Room, Kitchen, Bedroom, Corridor, Office.
Each scene contains furniture, everyday findable items, hazard obstacles, and signage.
"""

from typing import Dict, List, Any, Optional
import numpy as np

# Hazard Classifications
HAZARD_CRITICAL = "CRITICAL"    # Immediate collision / fall risk (stairs, steps, obstacles < 1.0m)
HAZARD_WARNING = "WARNING"      # Obstacle requiring route adjustment or attention
HAZARD_INFO = "INFORMATION"     # Helpful environmental awareness (chair, door, table)
HAZARD_NONE = "NONE"

# Hazard Types
TYPE_GROUND = "ground_level"    # Stairs, steps, floor obstacles, low furniture
TYPE_HEAD = "head_level"        # Low-hanging objects, open cabinets, projecting shelves
TYPE_GENERAL = "general"        # Narrow passages, doorways, room boundaries
TYPE_NONE = "none"


class SceneObject:
    """Represents a 3D physical object in the assistive indoor environment."""
    def __init__(
        self,
        object_id: str,
        name: str,
        category: str,
        position: List[float],      # [x, y, z] center coordinates in meters
        size: List[float],          # [dx, dy, dz] bounding dimensions in meters
        color: tuple,               # RGB tuple (0-255)
        hazard_level: str = HAZARD_NONE,
        hazard_type: str = TYPE_NONE,
        text_label: Optional[str] = None,
        is_obstacle: bool = True,
        is_interactable: bool = False,
        room: str = "living_room"
    ):
        self.id = object_id
        self.name = name
        self.category = category
        self.position = np.array(position, dtype=np.float32)
        self.size = np.array(size, dtype=np.float32)
        self.color = color
        self.hazard_level = hazard_level
        self.hazard_type = hazard_type
        self.text_label = text_label
        self.is_obstacle = is_obstacle
        self.is_interactable = is_interactable
        self.room = room

    @property
    def bounding_box_3d(self) -> np.ndarray:
        """Returns [[min_x, min_y, min_z], [max_x, max_y, max_z]]"""
        half = self.size / 2.0
        return np.array([self.position - half, self.position + half])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "position": self.position.tolist(),
            "size": self.size.tolist(),
            "hazard_level": self.hazard_level,
            "hazard_type": self.hazard_type,
            "text_label": self.text_label,
            "room": self.room
        }


def get_default_apartment_scene() -> Dict[str, Any]:
    """
    Constructs a complete 5-room connected indoor apartment floor plan.
    Rooms:
      - living_room: [0, 0] to [6.0, 5.0]
      - kitchen: [0, 5.0] to [5.0, 10.0]
      - corridor: [5.0, 0.0] to [8.0, 10.0]
      - bedroom: [8.0, 5.0] to [13.0, 10.0]
      - office: [8.0, 0.0] to [13.0, 5.0]
    Ceiling height: 2.7m
    """
    rooms = {
        "living_room": {
            "name": "Living Room",
            "bounds": [0.0, 0.0, 5.0, 5.0],  # [xmin, ymin, xmax, ymax]
            "center": [2.5, 2.5, 0.0],
            "floor_color": (210, 180, 140), # warm tan wood
            "wall_color": (235, 235, 230),
            "nav_waypoint": [2.5, 2.5, 1.6]
        },
        "kitchen": {
            "name": "Kitchen",
            "bounds": [0.0, 5.0, 5.0, 10.0],
            "center": [2.5, 7.5, 0.0],
            "floor_color": (220, 225, 230), # ceramic tile
            "wall_color": (240, 242, 245),
            "nav_waypoint": [2.5, 7.5, 1.6]
        },
        "corridor": {
            "name": "Corridor",
            "bounds": [5.0, 0.0, 8.0, 10.0],
            "center": [6.5, 5.0, 0.0],
            "floor_color": (190, 170, 150),
            "wall_color": (245, 245, 240),
            "nav_waypoint": [6.5, 5.0, 1.6]
        },
        "bedroom": {
            "name": "Bedroom",
            "bounds": [8.0, 5.0, 13.0, 10.0],
            "center": [10.5, 7.5, 0.0],
            "floor_color": (180, 160, 140), # soft carpet
            "wall_color": (225, 230, 235),
            "nav_waypoint": [10.5, 7.5, 1.6]
        },
        "office": {
            "name": "Office",
            "bounds": [8.0, 0.0, 13.0, 5.0],
            "center": [10.5, 2.5, 0.0],
            "floor_color": (160, 140, 120), # dark parquet
            "wall_color": (230, 230, 235),
            "nav_waypoint": [10.5, 2.5, 1.6]
        }
    }

    # Doorways connecting rooms [x, y, width, connect_rooms]
    doors = [
        {"id": "door_living_corridor", "pos": [5.0, 2.5], "width": 1.2, "rooms": ["living_room", "corridor"], "label": "LIVING ROOM DOOR"},
        {"id": "door_kitchen_corridor", "pos": [5.0, 7.5], "width": 1.2, "rooms": ["kitchen", "corridor"], "label": "KITCHEN DOOR"},
        {"id": "door_kitchen_living", "pos": [2.5, 5.0], "width": 1.4, "rooms": ["living_room", "kitchen"], "label": "ARCHWAY"},
        {"id": "door_bedroom_corridor", "pos": [8.0, 7.5], "width": 1.2, "rooms": ["corridor", "bedroom"], "label": "BEDROOM DOOR"},
        {"id": "door_office_corridor", "pos": [8.0, 2.5], "width": 1.2, "rooms": ["corridor", "office"], "label": "OFFICE DOOR"},
        {"id": "door_exit_corridor", "pos": [6.5, 9.8], "width": 1.2, "rooms": ["corridor", "exterior"], "label": "EXIT"}
    ]

    objects: List[SceneObject] = []

    # ==================== LIVING ROOM ====================
    # Sofa
    objects.append(SceneObject(
        "living_sofa", "Sofa", "furniture",
        position=[1.5, 1.0, 0.45], size=[1.8, 0.8, 0.8],
        color=(70, 90, 120), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="living_room"
    ))
    # Coffee Table
    objects.append(SceneObject(
        "living_coffee_table", "Coffee Table", "furniture",
        position=[1.5, 2.2, 0.25], size=[1.1, 0.6, 0.45],
        color=(120, 80, 50), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="living_room"
    ))
    # TV Unit / Stand
    objects.append(SceneObject(
        "living_tv_stand", "TV Console", "furniture",
        position=[1.5, 4.4, 0.35], size=[1.6, 0.4, 0.65],
        color=(50, 50, 50), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="living_room"
    ))
    # TV Screen
    objects.append(SceneObject(
        "living_tv_screen", "Television", "electronics",
        position=[1.5, 4.4, 1.0], size=[1.2, 0.1, 0.7],
        color=(20, 20, 20), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        room="living_room"
    ))
    # Armchair (seating goal!)
    objects.append(SceneObject(
        "living_armchair", "Empty Armchair", "furniture",
        position=[3.8, 1.2, 0.45], size=[0.8, 0.8, 0.85],
        color=(130, 85, 70), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="living_room"
    ))
    # Everyday Item: Keys (on coffee table)
    objects.append(SceneObject(
        "item_keys", "House Keys", "personal_item",
        position=[1.4, 2.2, 0.48], size=[0.12, 0.08, 0.04],
        color=(210, 190, 80), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="living_room"
    ))
    # Everyday Item: TV Remote (on coffee table)
    objects.append(SceneObject(
        "item_tv_remote", "TV Remote", "electronics",
        position=[1.7, 2.1, 0.47], size=[0.18, 0.06, 0.03],
        color=(30, 30, 30), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="living_room"
    ))
    # Everyday Item: Walking Cane (propped against sofa)
    objects.append(SceneObject(
        "item_walking_cane", "Walking Cane", "accessibility_tool",
        position=[0.5, 0.9, 0.55], size=[0.06, 0.06, 1.05],
        color=(240, 50, 50), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="living_room"
    ))

    # ==================== KITCHEN ====================
    # Kitchen Counter & Sink
    objects.append(SceneObject(
        "kitchen_counter", "Kitchen Counter", "furniture",
        position=[1.0, 9.2, 0.45], size=[1.8, 0.7, 0.9],
        color=(200, 200, 205), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="kitchen"
    ))
    # Refrigerator
    objects.append(SceneObject(
        "kitchen_fridge", "Refrigerator", "appliance",
        position=[0.5, 6.2, 0.9], size=[0.8, 0.8, 1.8],
        color=(220, 220, 220), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="kitchen"
    ))
    # Dining Table
    objects.append(SceneObject(
        "kitchen_table", "Dining Table", "furniture",
        position=[3.0, 7.5, 0.4], size=[1.4, 0.9, 0.76],
        color=(140, 100, 70), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="kitchen"
    ))
    # Dining Chair 1 (empty seat)
    objects.append(SceneObject(
        "kitchen_chair_1", "Dining Chair", "furniture",
        position=[3.0, 6.7, 0.45], size=[0.45, 0.45, 0.85],
        color=(110, 75, 50), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="kitchen"
    ))
    # Dining Chair 2
    objects.append(SceneObject(
        "kitchen_chair_2", "Dining Chair", "furniture",
        position=[3.0, 8.3, 0.45], size=[0.45, 0.45, 0.85],
        color=(110, 75, 50), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="kitchen"
    ))
    # HEAD-LEVEL HAZARD: Open Upper Cabinet Door (projecting at head height 1.65m)
    objects.append(SceneObject(
        "hazard_open_cabinet", "Open Cabinet Door", "hazard",
        position=[1.2, 9.0, 1.68], size=[0.55, 0.4, 0.5],
        color=(180, 80, 40), hazard_level=HAZARD_CRITICAL, hazard_type=TYPE_HEAD,
        room="kitchen"
    ))
    # Everyday Item: Water Bottle (on kitchen table)
    objects.append(SceneObject(
        "item_water_bottle", "Water Bottle", "container",
        position=[2.8, 7.4, 0.88], size=[0.08, 0.08, 0.24],
        color=(40, 130, 230), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="kitchen"
    ))
    # Everyday Item: Coffee Mug (on kitchen table)
    objects.append(SceneObject(
        "item_coffee_mug", "Coffee Mug", "container",
        position=[3.2, 7.5, 0.82], size=[0.1, 0.1, 0.12],
        color=(240, 240, 240), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="kitchen"
    ))

    # ==================== CORRIDOR ====================
    # GROUND-LEVEL HAZARD: Steps / Stairs down leading to sunken lobby
    objects.append(SceneObject(
        "hazard_stairs_steps", "Flight of Steps", "hazard",
        position=[6.5, 8.5, 0.1], size=[1.6, 1.0, 0.25],
        color=(180, 60, 60), hazard_level=HAZARD_CRITICAL, hazard_type=TYPE_GROUND,
        text_label="WATCH YOUR STEP", room="corridor"
    ))
    # GROUND-LEVEL HAZARD: Floor obstacle / Storage Box left in hallway
    objects.append(SceneObject(
        "hazard_floor_box", "Cardboard Box on Floor", "hazard",
        position=[6.4, 4.0, 0.2], size=[0.5, 0.45, 0.38],
        color=(170, 130, 90), hazard_level=HAZARD_CRITICAL, hazard_type=TYPE_GROUND,
        room="corridor"
    ))
    # HEAD-LEVEL HAZARD: Low Hanging Chandelier / Pendant Light
    objects.append(SceneObject(
        "hazard_low_pendant_light", "Low-Hanging Light Fixture", "hazard",
        position=[6.5, 6.2, 1.72], size=[0.35, 0.35, 0.4],
        color=(240, 200, 50), hazard_level=HAZARD_CRITICAL, hazard_type=TYPE_HEAD,
        room="corridor"
    ))
    # SIGN: EXIT SIGN
    objects.append(SceneObject(
        "sign_exit", "Exit Sign", "sign",
        position=[6.5, 9.75, 2.1], size=[0.6, 0.05, 0.25],
        color=(30, 180, 60), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        text_label="EXIT", room="corridor"
    ))

    # ==================== BEDROOM ====================
    # Bed
    objects.append(SceneObject(
        "bedroom_bed", "Queen Bed", "furniture",
        position=[10.8, 8.5, 0.35], size=[1.8, 2.0, 0.65],
        color=(60, 80, 120), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="bedroom"
    ))
    # Nightstand
    objects.append(SceneObject(
        "bedroom_nightstand", "Nightstand", "furniture",
        position=[9.4, 9.2, 0.3], size=[0.55, 0.5, 0.6],
        color=(100, 70, 50), hazard_level=HAZARD_INFO, hazard_type=TYPE_GROUND,
        room="bedroom"
    ))
    # Wardrobe / Closet
    objects.append(SceneObject(
        "bedroom_wardrobe", "Wardrobe", "furniture",
        position=[12.4, 6.5, 1.0], size=[0.6, 1.6, 2.0],
        color=(80, 60, 45), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="bedroom"
    ))
    # FIND MY OBJECT & OCR: Medicine Bottle (with Prescription Label!)
    objects.append(SceneObject(
        "item_medicine_bottle", "Medicine Bottle", "medical",
        position=[9.4, 9.2, 0.68], size=[0.08, 0.08, 0.14],
        color=(235, 115, 30), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        text_label="Rx: AMOXICILLIN 500MG - TAKE 1 CAPSULE DAILY",
        is_interactable=True, room="bedroom"
    ))
    # Everyday Item: Reading Glasses (on nightstand)
    objects.append(SceneObject(
        "item_glasses", "Reading Glasses", "personal_item",
        position=[9.5, 9.1, 0.63], size=[0.14, 0.06, 0.04],
        color=(20, 20, 20), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="bedroom"
    ))

    # ==================== OFFICE ====================
    # Computer Desk
    objects.append(SceneObject(
        "office_desk", "Office Workstation Desk", "furniture",
        position=[11.0, 1.2, 0.4], size=[1.6, 0.8, 0.75],
        color=(130, 95, 65), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        room="office"
    ))
    # Office Swivel Chair (empty seat)
    objects.append(SceneObject(
        "office_chair", "Office Chair", "furniture",
        position=[11.0, 2.1, 0.45], size=[0.55, 0.55, 0.95],
        color=(30, 30, 30), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="office"
    ))
    # Everyday Item: Smartphone (on desk)
    objects.append(SceneObject(
        "item_smartphone", "Smartphone", "electronics",
        position=[10.7, 1.2, 0.78], size=[0.15, 0.08, 0.02],
        color=(15, 15, 20), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="office"
    ))
    # Everyday Item: Laptop / Book
    objects.append(SceneObject(
        "item_laptop", "Laptop Computer", "electronics",
        position=[11.2, 1.2, 0.8], size=[0.32, 0.24, 0.04],
        color=(190, 190, 200), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        is_interactable=True, room="office"
    ))
    # SIGN: Caution Wet Floor (placed near door)
    objects.append(SceneObject(
        "sign_wet_floor", "Caution Wet Floor Sign", "hazard",
        position=[8.6, 2.2, 0.3], size=[0.35, 0.3, 0.55],
        color=(240, 220, 20), hazard_level=HAZARD_WARNING, hazard_type=TYPE_GROUND,
        text_label="CAUTION: WET FLOOR", room="office"
    ))
    # DOOR LABEL: Office Door Sign
    objects.append(SceneObject(
        "sign_office_door", "Office Door Sign", "sign",
        position=[7.95, 2.5, 1.7], size=[0.05, 0.35, 0.15],
        color=(40, 40, 40), hazard_level=HAZARD_INFO, hazard_type=TYPE_NONE,
        text_label="OFFICE - ROOM 102", room="corridor"
    ))

    return {
        "rooms": rooms,
        "doors": doors,
        "objects": objects,
        "world_bounds": [0.0, 0.0, 13.0, 10.0, 2.7], # [xmin, ymin, xmax, ymax, zmax]
        "default_avatar_start": {
            "position": [2.5, 2.5, 1.60], # Standard human eye level 1.6m in Living Room
            "yaw": 0.0,                     # Looking toward East (+X)
            "pitch": 0.0                    # Level horizon
        }
    }

