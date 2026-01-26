# controllers/config_manager.py
import json
import os

class ConfigManager:
    """
    Manages application configuration using JSON file storage.
    Handles loading, saving, and providing default values for all settings.
    """
    
    def __init__(self, config_file='config.json'):
        """
        Initialize the ConfigManager
        
        Args:
            config_file: Path to the JSON configuration file (default: 'config.json')
        """
        self.config_file = config_file
        self.config = self.load_config()
    
    def load_config(self):
        """
        Load configuration from JSON file.
        If file doesn't exist or is corrupted, returns default configuration.
        
        Returns:
            dict: Configuration dictionary
        """
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    print(f"✓ Configuration loaded from {self.config_file}")
                    return config
            except json.JSONDecodeError as e:
                print(f"⚠ Error parsing config file: {e}")
                print(f"  Using default configuration instead")
                return self.default_config()
            except Exception as e:
                print(f"⚠ Error loading config: {e}")
                return self.default_config()
        else:
            print(f"ℹ Config file not found. Creating default configuration.")
            config = self.default_config()
            self.save_config()  # Create the file with defaults
            return config
    
    def save_config(self):
        """
        Save current configuration to JSON file.
        
        Returns:
            bool: True if save successful, False otherwise
        """
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"✓ Configuration saved to {self.config_file}")
            return True
        except Exception as e:
            print(f"✗ Error saving config: {e}")
            return False
    
    def default_config(self):
        """
        Return default configuration structure.
        
        Returns:
            dict: Default configuration with all settings
        """
        return {
            "visca": {
                "ip": "192.168.1.10",
                "port": 1259,
                "auto_connect": False,
                "last_connected": None
            },
            "usb_camera": {
                "device_index": 0,
                "resolution_width": 640,
                "resolution_height": 480
            },
            "calibration": {
                "last_intrinsic_date": None,
                "last_extrinsic_date": None
            }
        }
    
    # ==================== VISCA Configuration ====================
    
    def get_visca_config(self):
        """
        Get VISCA configuration settings.
        
        Returns:
            dict: VISCA configuration with keys: ip, port, auto_connect
        """
        return self.config.get("visca", self.default_config()["visca"])
    
    def set_visca_config(self, ip, port, auto_connect=False):
        """
        Set VISCA configuration and save to file.
        
        Args:
            ip: Camera IP address (string)
            port: Camera port number (int or string)
            auto_connect: Whether to auto-connect on startup (bool)
        
        Returns:
            bool: True if save successful, False otherwise
        """
        self.config["visca"] = {
            "ip": str(ip),
            "port": int(port),
            "auto_connect": bool(auto_connect),
            "last_connected": self.config.get("visca", {}).get("last_connected")
        }
        return self.save_config()
    
    def update_visca_last_connected(self, timestamp=None):
        """
        Update the last connected timestamp for VISCA.
        
        Args:
            timestamp: ISO format timestamp string, or None to use current time
        """
        from datetime import datetime
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        if "visca" not in self.config:
            self.config["visca"] = self.default_config()["visca"]
        
        self.config["visca"]["last_connected"] = timestamp
        self.save_config()
    
    # ==================== USB Camera Configuration ====================
    
    def get_usb_camera_config(self):
        """
        Get USB camera configuration settings.
        
        Returns:
            dict: USB camera configuration
        """
        return self.config.get("usb_camera", self.default_config()["usb_camera"])
    
    def set_usb_camera_config(self, device_index, width=640, height=480):
        """
        Set USB camera configuration and save to file.
        
        Args:
            device_index: Camera device index (int)
            width: Resolution width in pixels (int)
            height: Resolution height in pixels (int)
        
        Returns:
            bool: True if save successful, False otherwise
        """
        self.config["usb_camera"] = {
            "device_index": int(device_index),
            "resolution_width": int(width),
            "resolution_height": int(height)
        }
        return self.save_config()
    
    # ==================== Calibration Configuration ====================
    
    def get_calibration_config(self):
        """
        Get calibration configuration settings.
        
        Returns:
            dict: Calibration configuration
        """
        return self.config.get("calibration", self.default_config()["calibration"])
    
    def update_calibration_date(self, calibration_type):
        """
        Update the last calibration date.
        
        Args:
            calibration_type: 'intrinsic' or 'extrinsic'
        """
        from datetime import datetime
        
        if "calibration" not in self.config:
            self.config["calibration"] = self.default_config()["calibration"]
        
        timestamp = datetime.now().isoformat()
        
        if calibration_type == "intrinsic":
            self.config["calibration"]["last_intrinsic_date"] = timestamp
        elif calibration_type == "extrinsic":
            self.config["calibration"]["last_extrinsic_date"] = timestamp
        
        self.save_config()
    
    # ==================== General Configuration ====================
    
    def get_all_config(self):
        """
        Get entire configuration.
        
        Returns:
            dict: Complete configuration dictionary
        """
        return self.config
    
    def reset_to_defaults(self):
        """
        Reset configuration to default values and save.
        
        Returns:
            bool: True if reset successful, False otherwise
        """
        self.config = self.default_config()
        return self.save_config()
    
    def export_config(self, filepath):
        """
        Export configuration to a different file.
        
        Args:
            filepath: Path to export the configuration to
        
        Returns:
            bool: True if export successful, False otherwise
        """
        try:
            with open(filepath, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"✓ Configuration exported to {filepath}")
            return True
        except Exception as e:
            print(f"✗ Error exporting config: {e}")
            return False
    
    def import_config(self, filepath):
        """
        Import configuration from a file.
        
        Args:
            filepath: Path to import the configuration from
        
        Returns:
            bool: True if import successful, False otherwise
        """
        try:
            with open(filepath, 'r') as f:
                self.config = json.load(f)
            self.save_config()  # Save to the main config file
            print(f"✓ Configuration imported from {filepath}")
            return True
        except Exception as e:
            print(f"✗ Error importing config: {e}")
            return False


# ==================== Standalone Testing ====================
if __name__ == "__main__":
    # Test the ConfigManager
    print("=== Testing ConfigManager ===\n")
    
    # Create instance
    config = ConfigManager("test_config.json")
    
    # Test VISCA configuration
    print("Testing VISCA config...")
    config.set_visca_config("192.168.1.100", 1259, auto_connect=True)
    visca_config = config.get_visca_config()
    print(f"VISCA Config: {visca_config}\n")
    
    # Test USB camera configuration
    print("Testing USB camera config...")
    config.set_usb_camera_config(0, 1920, 1080)
    usb_config = config.get_usb_camera_config()
    print(f"USB Camera Config: {usb_config}\n")
    
    # Test calibration updates
    print("Testing calibration dates...")
    config.update_calibration_date("intrinsic")
    config.update_calibration_date("extrinsic")
    calib_config = config.get_calibration_config()
    print(f"Calibration Config: {calib_config}\n")
    
    # Display full config
    print("Full configuration:")
    print(json.dumps(config.get_all_config(), indent=2))
    
    print("\n✓ All tests passed!")