"""
vapi_client.py — Stub VAPI client for voice integration.

This is a placeholder that prints corrections to console.
Replace with actual VAPI SDK calls when ready to integrate.
"""

import json
import time
from pathlib import Path
from typing import Optional


class VAPIClient:
    """
    Stub VAPI voice client.

    In production, this will use the VAPI SDK to send voice prompts
    to the user in real-time during yoga sessions.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the VAPI client.

        Args:
            config_path: Path to vapi/config.json
        """
        self.config = self._load_config(config_path)
        self.api_key = self.config.get("vapi_api_key", "")
        self.base_url = self.config.get("vapi_base_url", "https://api.vapi.ai")
        self.is_connected = False
        self.last_sent_time = 0
        self._call_id = None

    def _load_config(self, config_path: Optional[str] = None) -> dict:
        """Load configuration from JSON file."""
        if config_path is None:
            config_path = str(Path(__file__).parent / "config.json")

        try:
            with open(config_path, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"[WARN] Config not found at {config_path}, using defaults")
            return {}

    def connect(self) -> bool:
        """
        Establish connection to VAPI.

        TODO: Implement actual VAPI SDK connection:
            - Initialize VAPI SDK with API key
            - Create a new call/session
            - Set up audio streaming
        """
        if not self.api_key:
            print("[VAPI STUB] No API key configured. Running in stub mode.")
            print("[VAPI STUB] Set 'vapi_api_key' in vapi/config.json to enable real voice.")
            self.is_connected = True  # Stub mode
            return True

        # TODO: Real VAPI connection
        # from vapi import Vapi
        # self.vapi = Vapi(api_key=self.api_key)
        # self.call = self.vapi.start(...)
        print("[VAPI] Connecting to VAPI servers...")
        self.is_connected = True
        return True

    def send_correction(self, prompt: str) -> bool:
        """
        Send a correction prompt to VAPI for voice synthesis.

        In stub mode, prints to console. In production, sends to VAPI API.

        Args:
            prompt: Natural language correction prompt

        Returns:
            True if sent successfully
        """
        if not self.is_connected:
            print("[VAPI] Not connected! Call connect() first.")
            return False

        cooldown = self.config.get("debounce", {}).get("api_cooldown_seconds", 5)
        elapsed = time.time() - self.last_sent_time
        if elapsed < cooldown:
            remaining = cooldown - elapsed
            print(f"[VAPI] Cooldown active ({remaining:.1f}s remaining). Skipping.")
            return False

        # Stub: print to console
        print(f"\n🗣️  [VAPI VOICE]: \"{prompt}\"\n")

        # TODO: Real VAPI call
        # self.vapi.send({
        #     "type": "add-message",
        #     "message": {
        #         "role": "system",
        #         "content": prompt
        #     }
        # })

        self.last_sent_time = time.time()
        return True

    def disconnect(self) -> None:
        """Disconnect from VAPI."""
        if self.is_connected:
            # TODO: self.vapi.stop()
            print("[VAPI] Disconnected.")
            self.is_connected = False

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.disconnect()


if __name__ == "__main__":
    print("=== VAPI Client Stub Demo ===\n")

    with VAPIClient() as client:
        client.send_correction("The user's right arm is too low. Instruct them to raise it.")
        time.sleep(1)
        client.send_correction("This should be blocked by cooldown...")
        print("Waiting for cooldown...")
        time.sleep(5)
        client.send_correction("The user's left knee needs to bend more.")

    print("\n✅ Demo complete!")
