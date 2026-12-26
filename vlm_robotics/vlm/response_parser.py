"""Strict JSON parser and validator for Qwen2.5-VL responses."""

import re
import json
from typing import Dict, Any, Tuple, Optional


class VLMResponseParser:
    """Extracts, validates, and sanitizes JSON responses from local VLM."""

    ALLOWED_TASKS = {"pick_and_place", "pyramid", "stack", "line", "sort", "clear", "multi_step", "pick", "inspect", "home", "status"}

    @classmethod
    def extract_json(cls, raw_text: str) -> Optional[Dict[str, Any]]:
        """Extract JSON object from raw LLM output string."""
        if not raw_text:
            return None

        # Clean markdown code blocks
        clean_text = raw_text.strip()
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean_text, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            # Look for any outermost curly braces
            match2 = re.search(r"(\{.*\})", clean_text, re.DOTALL)
            if match2:
                json_str = match2.group(1)
            else:
                json_str = clean_text

        try:
            parsed = json.loads(json_str)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        return None

    @classmethod
    def validate(cls, parsed: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Validate parsed response against required robotics schema.
        Returns: (is_valid, error_message, validated_dict)
        """
        if not isinstance(parsed, dict):
            return False, "Response is not a valid JSON object.", {}

        task = parsed.get("task", "").lower()
        if not task:
            return False, "Missing 'task' field in VLM response.", {}

        # Allow slight synonyms
        if "pyramid" in task:
            task = "pyramid"
        elif "line" in task or "row" in task:
            task = "line"
        elif "stack" in task or "tower" in task or "building" in task or "construct" in task or ("build" in task and "pyramid" not in task):
            task = "stack"
        elif "clear" in task:
            task = "clear"
        elif "sort" in task:
            task = "sort"
        elif "multi" in task and "step" in task:
            task = "multi_step"
        elif "pick" in task and ("place" in task or "move" in task):
            task = "pick_and_place"
        elif "pick" in task or "grab" in task or "grasp" in task or "lift" in task:
            task = "pick"
        elif "inspect" in task or "identify" in task or "look" in task or "describe" in task:
            task = "inspect"
        elif "home" in task or "reset" in task:
            task = "home"

        if task not in cls.ALLOWED_TASKS:
            return False, f"Unsupported task type '{task}'.", {}

        confidence = float(parsed.get("confidence", 0.9))
        if confidence < 0.2:
            return False, f"VLM confidence too low ({confidence:.2f}).", {}

        target_obj = parsed.get("object")
        if target_obj:
            target_obj = str(target_obj).lower().replace(" ", "_")

        destination = parsed.get("destination")
        if destination is not None:
            destination = str(destination).strip().lower() or None

        # If destination is present and task is pick, promote to pick_and_place
        if destination and task == "pick":
            task = "pick_and_place"

        # If steps array is present for multi_step, sanitize each step
        raw_steps = parsed.get("steps")
        steps = None
        if isinstance(raw_steps, list) and raw_steps:
            steps = []
            for st in raw_steps:
                if isinstance(st, dict):
                    st_task = str(st.get("task", "pick_and_place")).lower()
                    st_obj = st.get("object")
                    st_dest = st.get("destination")
                    steps.append({
                        "task": st_task,
                        "object": str(st_obj).lower().replace(" ", "_") if st_obj else None,
                        "destination": str(st_dest).strip().lower() if st_dest else None,
                    })
            if len(steps) > 1 and task not in ("pyramid", "stack", "line", "sort", "clear"):
                task = "multi_step"

        # Note: allow pick / pick_and_place without object ONLY if caller checks held object or fallback
        if task in ("pick", "pick_and_place") and not target_obj and not steps:
            if not destination:
                return False, "Task requires an 'object' specification.", {}

        target_objects = parsed.get("target_objects")
        if isinstance(target_objects, list):
            target_objects = [str(x).lower().replace(" ", "_") for x in target_objects if x]

        validated = {
            "task": task,
            "object": target_obj,
            "object_type": parsed.get("object_type"),
            "target_objects": target_objects,
            "category": parsed.get("category"),
            "side": parsed.get("side"),
            "destination": destination,
            "spatial_relation": parsed.get("spatial_relation"),
            "steps": steps,
            "answer": parsed.get("answer"),
            "box_2d": parsed.get("box_2d"),
            "base_object": parsed.get("base_object"),
            "stacked_objects": parsed.get("stacked_objects"),
            "confidence": confidence,
            "reasoning": parsed.get("reasoning", ""),
            "raw": parsed,
        }

        # If inspect, pass through identified_objects
        if "identified_objects" in parsed:
            validated["identified_objects"] = parsed["identified_objects"]

        return True, "Success", validated
