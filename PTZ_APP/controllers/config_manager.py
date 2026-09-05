# controllers/config_manager.py
import json
import os
from PyQt6.QtCore import QObject, pyqtSignal


class ConfigManager(QObject):
    """
    Manages application configuration using JSON file storage.
    Handles loading, saving, and providing default values for all settings.
    """

    active_profile_changed = pyqtSignal(str)

    def __init__(self, config_file='config.json'):
        super().__init__()
        self.config_file = config_file
        self.config = self.load_config()

    def load_config(self):
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    # Merge any missing keys from default (handles upgrades)
                    config = self._merge_defaults(config)
                    print(f"✓ Configuration loaded from {self.config_file}")
                    return config
            except json.JSONDecodeError as e:
                print(f"⚠ Error parsing config file: {e}. Using defaults.")
                return self.default_config()
            except Exception as e:
                print(f"⚠ Error loading config: {e}. Using defaults.")
                return self.default_config()
        else:
            print(f"ℹ Config file not found. Creating default configuration.")
            config = self.default_config()
            self.config = config
            self.save_config()
            return config

    def _merge_defaults(self, loaded):
        """
        Ensure any keys added in default_config() that are missing from an
        older config.json are filled in, so the app never KeyErrors on new fields.
        """
        defaults = self.default_config()
        for section, values in defaults.items():
            if section not in loaded:
                loaded[section] = values
            elif isinstance(values, dict):
                for key, default_val in values.items():
                    if key not in loaded[section]:
                        loaded[section][key] = default_val
        return loaded

    def save_config(self):
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"✓ Configuration saved to {self.config_file}")
            return True
        except Exception as e:
            print(f"✗ Error saving config: {e}")
            return False

    def default_config(self):
        return {
            "visca": {
                "ip": "192.168.1.50",
                "port": 1259,
                "listen_ip": "0.0.0.0",
                "command_profile": "default",
                "manual_left_limit_angle": None,
                "manual_right_limit_angle": None,
                "last_connected": None
            },
            "usb_camera": {
                "device_index": 0,
                "resolution_width": 640,
                "resolution_height": 480
            },
            "calibration": {
                "last_intrinsic_date": None,
                "last_extrinsic_date": None,
                "active_camera_json": "camera.json",
                "active_camera_profile": None
            },
            "camera_profiles": {}
        }

    # ==================== VISCA Configuration ====================

    def get_visca_config(self):
        config = self.config.get("visca", self.default_config()["visca"])
        # Ignore legacy transport/startup flags. The application always uses
        # VISCA-over-IP and connects only when the user requests it.
        config.pop("auto_connect", None)
        config.pop("raw_visca", None)
        config.setdefault("listen_ip", "0.0.0.0")
        config.setdefault("command_profile", "default")
        config.setdefault("manual_left_limit_angle", None)
        config.setdefault("manual_right_limit_angle", None)
        return config

    def set_visca_config(
        self, ip, port, auto_connect=False, raw_visca=False,
        listen_ip=None,
        command_profile="default"
    ):
        existing = self.config.get("visca", {})
        self.config["visca"] = {
            "ip": str(ip),
            "port": int(port),
            "listen_ip": str(listen_ip or existing.get("listen_ip") or "0.0.0.0"),
            "command_profile": str(command_profile or "default"),
            "manual_left_limit_angle": existing.get("manual_left_limit_angle"),
            "manual_right_limit_angle": existing.get("manual_right_limit_angle"),
            "last_connected": existing.get("last_connected")
        }
        return self.save_config()

    def set_manual_pan_limit(self, side, angle):
        if "visca" not in self.config:
            self.config["visca"] = self.default_config()["visca"]
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        key = f"manual_{side}_limit_angle"
        self.config["visca"][key] = None if angle is None else float(angle)
        return self.save_config()

    def update_visca_last_connected(self, timestamp=None):
        from datetime import datetime
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        if "visca" not in self.config:
            self.config["visca"] = self.default_config()["visca"]
        self.config["visca"]["last_connected"] = timestamp
        self.save_config()

    # ==================== USB Camera Configuration ====================

    def get_usb_camera_config(self):
        return self.config.get("usb_camera", self.default_config()["usb_camera"])

    def set_usb_camera_config(self, device_index, width=640, height=480):
        self.config["usb_camera"] = {
            "device_index": int(device_index),
            "resolution_width": int(width),
            "resolution_height": int(height)
        }
        return self.save_config()

    # ==================== Camera Profiles ====================

    def get_camera_profiles(self):
        profiles = self.config.get("camera_profiles")
        if not isinstance(profiles, dict):
            profiles = {}
            self.config["camera_profiles"] = profiles
        return profiles

    def save_camera_profile(self, name, profile):
        name = str(name).strip()
        if not name:
            raise ValueError("Profile name cannot be empty")
        profiles = self.get_camera_profiles()
        merged = dict(profiles.get(name, {}))
        merged.update(profile)
        profiles[name] = merged
        return self.save_config()

    def delete_camera_profile(self, name):
        name = str(name).strip()
        profiles = self.get_camera_profiles()
        if name not in profiles:
            return False

        del profiles[name]
        calibration = self.config.setdefault("calibration", {})
        removed_active_profile = calibration.get("active_camera_profile") == name
        if removed_active_profile:
            calibration["active_camera_profile"] = None
        saved = self.save_config()
        if saved and removed_active_profile:
            self.active_profile_changed.emit("")
        return saved

    def get_active_camera_profile(self):
        return self.get_calibration_config().get("active_camera_profile")

    def set_active_camera_profile(self, name):
        if name is not None:
            name = str(name).strip()
            if name not in self.get_camera_profiles():
                raise ValueError(f"Unknown camera profile: {name}")
        self.config.setdefault("calibration", {})["active_camera_profile"] = name
        saved = self.save_config()
        if saved:
            self.active_profile_changed.emit(name or "")
        return saved

    def get_profile_intrinsic(self, name=None):
        name = name or self.get_active_camera_profile()
        if not name:
            return None
        profile = self.get_camera_profiles().get(name)
        if not profile:
            return None
        intrinsic = profile.get("intrinsic")
        return intrinsic if isinstance(intrinsic, dict) else None

    def set_profile_intrinsic(self, name, intrinsic):
        profiles = self.get_camera_profiles()
        if name not in profiles:
            raise ValueError(f"Unknown camera profile: {name}")
        profiles[name]["intrinsic"] = dict(intrinsic)
        self.config.setdefault("calibration", {})["active_camera_profile"] = name
        self.config["calibration"]["last_intrinsic_date"] = __import__(
            "datetime"
        ).datetime.now().isoformat()
        saved = self.save_config()
        if saved:
            self.active_profile_changed.emit(name)
        return saved

    def register_profile_extrinsic(self, name, calibration_name, filepath, metadata=None):
        profiles = self.get_camera_profiles()
        if name not in profiles:
            raise ValueError(f"Unknown camera profile: {name}")

        entry = {"file": str(filepath)}
        if metadata:
            entry.update(dict(metadata))
        extrinsics = profiles[name].setdefault("extrinsics", {})
        extrinsics[str(calibration_name)] = entry
        profiles[name]["active_extrinsic"] = str(filepath)

        calibration = self.config.setdefault("calibration", {})
        calibration["active_camera_profile"] = name
        calibration["active_camera_json"] = str(filepath)
        calibration["last_extrinsic_date"] = __import__(
            "datetime"
        ).datetime.now().isoformat()
        saved = self.save_config()
        if saved:
            self.active_profile_changed.emit(name)
        return saved

    def set_profile_active_extrinsic(self, name, filepath):
        profiles = self.get_camera_profiles()
        if name not in profiles:
            raise ValueError(f"Unknown camera profile: {name}")
        requested_path = __import__("pathlib").Path(filepath)
        requested_key = str(requested_path.resolve()).casefold()
        known_files = {
            str(__import__("pathlib").Path(entry.get("file")).resolve()).casefold():
            str(entry.get("file"))
            for entry in profiles[name].get("extrinsics", {}).values()
            if isinstance(entry, dict) and entry.get("file")
        }
        if requested_key not in known_files:
            raise ValueError("Calibration does not belong to this camera profile")
        filepath = known_files[requested_key]
        profiles[name]["active_extrinsic"] = filepath
        calibration = self.config.setdefault("calibration", {})
        calibration["active_camera_profile"] = name
        calibration["active_camera_json"] = filepath
        saved = self.save_config()
        if saved:
            self.active_profile_changed.emit(name)
        return saved

    def set_camera_profile_notes(self, name, notes):
        profiles = self.get_camera_profiles()
        if name not in profiles:
            raise ValueError(f"Unknown camera profile: {name}")
        profiles[name]["notes"] = str(notes)
        return self.save_config()

    # ==================== Calibration Configuration ====================

    def get_calibration_config(self):
        return self.config.get("calibration", self.default_config()["calibration"])

    def update_calibration_date(self, calibration_type):
        from datetime import datetime
        if "calibration" not in self.config:
            self.config["calibration"] = self.default_config()["calibration"]
        timestamp = datetime.now().isoformat()
        if calibration_type == "intrinsic":
            self.config["calibration"]["last_intrinsic_date"] = timestamp
        elif calibration_type == "extrinsic":
            self.config["calibration"]["last_extrinsic_date"] = timestamp
        self.save_config()

    def get_active_camera_json(self):
        """
        Return the path to the camera.json that the system should use.
        Falls back to 'camera.json' (root) if not set.
        """
        return self.config.get("calibration", {}).get(
            "active_camera_json",
            self.default_config()["calibration"]["active_camera_json"]
        )

    def set_active_camera_json(self, filepath):
        """
        Persist the selected camera calibration file path.

        Args:
            filepath: Absolute or relative path to a camera JSON file.
        """
        if "calibration" not in self.config:
            self.config["calibration"] = self.default_config()["calibration"]
        self.config["calibration"]["active_camera_json"] = str(filepath)
        self.config["calibration"]["last_extrinsic_date"] = __import__(
            'datetime').datetime.now().isoformat()
        return self.save_config()

    # ==================== General Configuration ====================

    def get_all_config(self):
        return self.config

    def reset_to_defaults(self):
        self.config = self.default_config()
        return self.save_config()

    def export_config(self, filepath):
        try:
            with open(filepath, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"✓ Configuration exported to {filepath}")
            return True
        except Exception as e:
            print(f"✗ Error exporting config: {e}")
            return False

    def import_config(self, filepath):
        try:
            with open(filepath, 'r') as f:
                self.config = json.load(f)
            self.save_config()
            print(f"✓ Configuration imported from {filepath}")
            return True
        except Exception as e:
            print(f"✗ Error importing config: {e}")
            return False


# ==================== Standalone Testing ====================
if __name__ == "__main__":
    print("=== Testing ConfigManager ===\n")

    config = ConfigManager("test_config.json")

    config.set_visca_config("192.168.1.100", 1259, auto_connect=True)
    print(f"VISCA Config: {config.get_visca_config()}\n")

    config.set_usb_camera_config(0, 1920, 1080)
    print(f"USB Camera Config: {config.get_usb_camera_config()}\n")

    config.update_calibration_date("intrinsic")
    config.update_calibration_date("extrinsic")

    config.set_active_camera_json("calibration_data/camera_center.json")
    print(f"Active camera JSON: {config.get_active_camera_json()}\n")

    print(f"Calibration Config: {config.get_calibration_config()}\n")

    print("Full configuration:")
    print(json.dumps(config.get_all_config(), indent=2))
    print("\n✓ All tests passed!")
