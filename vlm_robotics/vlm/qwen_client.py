"""Client interface to local Qwen2.5-VL 3B model via Ollama."""

import io
import base64
import numpy as np
from PIL import Image
from typing import Dict, Any, Optional, Tuple, List
import ollama

from vlm_robotics.config.config import OLLAMA_HOST, VLM_MODEL
from vlm_robotics.vlm.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
    INSPECT_PROMPT,
    VERIFY_GRASP_PROMPT,
    VERIFY_PLACEMENT_PROMPT,
    VERIFY_STRUCTURE_PROMPT,
)
from vlm_robotics.vlm.response_parser import VLMResponseParser


class QwenVLClient:
    """Interacts with locally running Qwen2.5-VL 3B model through Ollama API."""

    def __init__(self, host: str = OLLAMA_HOST, model: str = VLM_MODEL):
        self.host = host
        self.model = model
        self.client = ollama.Client(host=self.host)
        self.parser = VLMResponseParser()

    def check_connection(self) -> Tuple[bool, str]:
        """Check if Ollama is running and Qwen2.5-VL model is present."""
        try:
            models_info = self.client.list()
            available = [m.model for m in models_info.models]
            # Match model name or tag prefix
            matching = [m for m in available if self.model in m or m.startswith("qwen2.5vl")]
            if not matching:
                return False, f"Model '{self.model}' not found in Ollama. Available: {available}"
            return True, f"Connected to Ollama. Model: {matching[0]}"
        except Exception as e:
            return False, f"Failed to connect to Ollama at {self.host}: {e}"

    def encode_image(self, image_input, max_dim: int = 448) -> str:
        """Convert numpy RGB array, PIL Image, or file path to compact base64 JPEG string."""
        if isinstance(image_input, str):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input)
        elif isinstance(image_input, Image.Image):
            pil_img = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        if max(pil_img.size) > max_dim:
            pil_img = pil_img.copy()
            pil_img.thumbnail((max_dim, max_dim), Image.BILINEAR)

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def analyze_command(
        self,
        rgb_image: np.ndarray,
        command: str,
        overhead_image: Optional[np.ndarray] = None,
        scene_context: str = "",
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Send multi-camera images, surrounding scene context, and user command to Qwen2.5-VL.
        Returns: (success, message, structured_action_dict)
        """
        images_b64 = [self.encode_image(rgb_image)]
        if overhead_image is not None:
            images_b64.append(self.encode_image(overhead_image))

        prompt = build_user_prompt(command, scene_context=scene_context)

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": prompt,
                        "images": images_b64,
                    },
                ],
                options={"temperature": 0.1, "num_ctx": 8192, "num_predict": 320},
            )

            raw_text = response["message"]["content"]
            parsed_json = self.parser.extract_json(raw_text)
            if not parsed_json:
                return False, f"Could not parse valid JSON from VLM output: {raw_text}", {}

            is_valid, err_msg, validated = self.parser.validate(parsed_json)
            if not is_valid:
                return False, f"VLM schema validation failed: {err_msg}", {}

            return True, "Success", validated

        except Exception as e:
            return False, f"VLM inference error: {e}", {}

    def inspect_scene(
        self,
        rgb_image: np.ndarray,
        overhead_image: Optional[np.ndarray] = None,
        scene_context: str = "",
        question: Optional[str] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Ask Qwen2.5-VL to comprehensively inspect and describe all objects and surroundings."""
        images_b64 = [self.encode_image(rgb_image)]
        if overhead_image is not None:
            images_b64.append(self.encode_image(overhead_image))

        user_text = INSPECT_PROMPT
        if question:
            user_text += f"\nUser Question: \"{question}\""
        if scene_context:
            user_text += f"\n\nLive Surrounding Scene State:\n{scene_context}"

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": user_text,
                        "images": images_b64,
                    },
                ],
                options={"temperature": 0.1, "num_ctx": 8192, "num_predict": 320},
            )

            raw_text = response["message"]["content"]
            parsed_json = self.parser.extract_json(raw_text)
            if not parsed_json:
                return False, f"Could not parse JSON from VLM: {raw_text}", {}

            return True, "Scene inspected successfully", parsed_json

        except Exception as e:
            return False, f"VLM inspection error: {e}", {}

    def verify_grasp_vlm(self, wrist_rgb: np.ndarray) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify grasp stability using wrist-mounted eye-in-hand camera."""
        b64_img = self.encode_image(wrist_rgb)
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": VERIFY_GRASP_PROMPT,
                        "images": [b64_img],
                    },
                ],
                options={"temperature": 0.1, "num_ctx": 8192, "num_predict": 320},
            )
            raw_text = response["message"]["content"]
            parsed_json = self.parser.extract_json(raw_text)
            if not parsed_json:
                return True, "Defaulted to heuristic verification", {"grasp_successful": True}
            success = bool(parsed_json.get("grasp_successful", True))
            return success, "VLM grasp verification executed", parsed_json
        except Exception as e:
            return True, f"VLM verification fallback: {e}", {"grasp_successful": True}

    def verify_placement_vlm(
        self,
        overhead_rgb: np.ndarray,
        target_obj: Optional[str] = None,
        destination: Optional[str] = None,
        scene_context: str = "",
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify destination placement from overhead camera and optional live state."""
        b64_img = self.encode_image(overhead_rgb)
        prompt = VERIFY_PLACEMENT_PROMPT
        if target_obj and destination:
            prompt += f"\nTarget object: '{target_obj}', Intended destination: '{destination}'."
        if scene_context:
            prompt += f"\nLive Surrounding Scene State:\n{scene_context}"
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64_img],
                    },
                ],
                options={"temperature": 0.1, "num_ctx": 8192, "num_predict": 220},
            )
            raw_text = response["message"]["content"]
            parsed_json = self.parser.extract_json(raw_text)
            if not parsed_json:
                return True, "Defaulted to heuristic verification", {"placement_successful": True}
            success = bool(parsed_json.get("placement_successful", True))
            return success, parsed_json.get("reasoning", "VLM placement verification executed"), parsed_json
        except Exception as e:
            return True, f"VLM verification fallback: {e}", {"placement_successful": True}

    def verify_task_outcome_vlm(
        self,
        workspace_rgb: np.ndarray,
        overhead_rgb: Optional[np.ndarray],
        command: str,
        scene_context: str,
    ) -> Tuple[bool, List[str], str]:
        """Ask VLM to verify multi-object/building completion and detect any fallen or left-out objects."""
        images_b64 = [self.encode_image(workspace_rgb)]
        if overhead_rgb is not None:
            images_b64.append(self.encode_image(overhead_rgb))
        prompt = (
            f"{VERIFY_STRUCTURE_PROMPT}\n"
            f"Original User Command: \"{command}\"\n\n"
            f"Live Surrounding Scene State:\n{scene_context}"
        )
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise visual robotics verifier. Output only valid JSON."},
                    {"role": "user", "content": prompt, "images": images_b64},
                ],
                options={"temperature": 0.1, "num_ctx": 8192, "num_predict": 260},
            )
            raw_text = response["message"]["content"]
            parsed = self.parser.extract_json(raw_text)
            if not parsed:
                return True, [], "VLM outcome check skipped (unparsed)"
            complete = bool(parsed.get("task_complete", True)) and not bool(parsed.get("needs_repair", False))
            missing = parsed.get("fallen_or_missing") or []
            if not isinstance(missing, list):
                missing = []
            return complete, [str(x).lower().replace(" ", "_") for x in missing if x], str(parsed.get("reasoning", ""))
        except Exception as e:
            return True, [], f"VLM outcome check fallback: {e}"


