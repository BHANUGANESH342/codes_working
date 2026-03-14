# config.py
import os
import json

# --- Configuration ---
# Use os.path.dirname(__file__) to get the directory where this config.py file resides
# This makes the path calculation more robust.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(PROJECT_ROOT, "facial_recognition_data")

# --- S3 Configuration ---
AWS_CONFIG_PATH = os.path.join(PROJECT_ROOT, 'aws_config.json') # Use PROJECT_ROOT
S3_TTD_FOLDER = "TTD/"  # Folder/prefix in S3
DEFAULT_BUCKET_NAME = "appstek-s3-data" # Fallback

def load_aws_config():
    """Loads AWS configuration from aws_config.json."""
    if not os.path.exists(AWS_CONFIG_PATH):
        # Create a default config file if it doesn't exist
        default_config = {
            "aws_access_key_id": "YOUR_DEFAULT_ACCESS_KEY_PLACEHOLDER",
            "aws_secret_access_key": "YOUR_DEFAULT_SECRET_KEY_PLACEHOLDER",
            "bucket_name": DEFAULT_BUCKET_NAME
        }
        try:
            # Ensure the directory for the config file exists
            os.makedirs(os.path.dirname(AWS_CONFIG_PATH), exist_ok=True)
            with open(AWS_CONFIG_PATH, 'w') as f:
                json.dump(default_config, f, indent=4)
            print(f"Created default AWS config file at {AWS_CONFIG_PATH}. Please update it with your real credentials.")
        except IOError as e:
            print(f"Error creating default AWS config file: {e}")
        return default_config
    else:
        try:
            with open(AWS_CONFIG_PATH, 'r') as f:
                config = json.load(f)
            # Basic check for keys
            required_keys = ["aws_access_key_id", "aws_secret_access_key", "bucket_name"]
            if not all(key in config for key in required_keys):
                 print(f"Warning: aws_config.json might be missing required keys or values.")
            return config
        except (json.JSONDecodeError, IOError, KeyError) as e: # Added KeyError
            print(f"Error loading AWS config from {AWS_CONFIG_PATH}: {e}")
            return {}

# --- Crucial: Assign the result of the function to a module-level variable ---
# This is the line that makes 'aws_config' importable from other modules.
aws_config = load_aws_config()

# Expose configuration values for import
# Note: S3_CLIENT will be initialized in utils.py
S3_CLIENT = None
BUCKET_NAME = aws_config.get("bucket_name", DEFAULT_BUCKET_NAME)
DATABASE_DIR = BASE_DIR # Directory to sync
