# utils.py
import os
import json
import ast
import cv2
import pandas as pd
import qrcode
from deepface import DeepFace
from datetime import datetime, timedelta
import numpy as np
import torch
import pywhatkit
import time
import threading

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


# utils.py additions for S3

import boto3  # Add this import if not already present
import json   # Add this import if not already present
import time   # Add this import if not already present
import threading # Add this import if not already present

# --- S3 Integration ---


BASE_DIR = "facial_recognition_data"
IMAGES_DIR = os.path.join(BASE_DIR, "images")
QRCODES_DIR = os.path.join(BASE_DIR, "qrcodes")
VALIDATION_IMAGES_DIR = os.path.join(BASE_DIR, "validation_images")
DATA_FILE = os.path.join(BASE_DIR, "registration_data.csv")
duplicate_IMG = os.path.join(BASE_DIR, "duplicate")
AADHAAR_IMAGES_DIR = os.path.join(BASE_DIR, "aadhaar_images")

for dir_path in [IMAGES_DIR, QRCODES_DIR, VALIDATION_IMAGES_DIR, duplicate_IMG, AADHAAR_IMAGES_DIR]:
    os.makedirs(dir_path, exist_ok=True)

if not os.path.exists(DATA_FILE):
    df = pd.DataFrame(
        columns=["Aadhar", "Name", "Mobile", "Date", "Time", "Action", "Darasana Time", "Validation Time"])
    df.to_csv(DATA_FILE, index=False)
    print(f"Created a new file: {DATA_FILE}")
else:
    print(f"The file {DATA_FILE} already exists.")

SSD_FILE = os.path.join(BASE_DIR, "ssd_registration.csv")
SD_FILE = os.path.join(BASE_DIR, "sd_registration.csv")
columns = ["Aadhar", "Name", "Mobile", "Date", "Time", "Action", "Darasana Time", "Validation Time"]
for file_path in [SSD_FILE, SD_FILE]:
    if not os.path.exists(file_path):
        pd.DataFrame(columns=columns).to_csv(file_path, index=False)
        print(f"Created a new file: {file_path}")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def clean_csv_in_place(base_dir, interval_minutes=1):
    csv_file_path = os.path.join(base_dir, "registration_data.csv")
    while True:
        try:
            if os.path.exists(csv_file_path):
                df = pd.read_csv(csv_file_path)
                if not df.empty:
                    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
                    current_datetime = datetime.now()
                    two_minutes_ago = current_datetime - timedelta(minutes=2)
                    df_cleaned = df[df['Datetime'] > two_minutes_ago]
                    df_cleaned.to_csv(csv_file_path, index=False)
                    print(f"Data cleaned at {current_datetime}. Old rows removed.")
        except Exception as e:
            print(f"Error in clean_csv_in_place: {e}")
        time.sleep(interval_minutes * 60)

# cleaning_thread = threading.Thread(target=clean_csv_in_place, args=(BASE_DIR, 1), daemon=True)
# cleaning_thread.start()
# utils.py (Additions at the END of the file)
# ... (your existing code) ...
# utils.py (Additions/Modifications at the END of the file)
# ... (your existing imports: os, time, threading, boto3, etc.) ...
# ... (your existing code) ...

# --- S3 Integration (Modified for Periodic Sync every 5s and Less Output) ---
import os
import time
import threading
import boto3
from config import aws_config, S3_TTD_FOLDER, DATABASE_DIR, BUCKET_NAME as CONFIG_BUCKET_NAME

# --- S3 Client Initialization ---
S3_CLIENT = None
BUCKET_NAME = CONFIG_BUCKET_NAME
S3_ENABLED = False

# Check if credentials are present in the loaded config
if (aws_config.get("aws_access_key_id") and
    aws_config.get("aws_secret_access_key") and
    aws_config.get("bucket_name")):

    try:
        S3_CLIENT = boto3.client(
            's3',
            region_name='ap-south-1',  # Adjust region if needed
            aws_access_key_id=aws_config.get('aws_access_key_id'),
            aws_secret_access_key=aws_config.get('aws_secret_access_key')
        )
        BUCKET_NAME = aws_config.get("bucket_name") # Confirm bucket name from config
        S3_ENABLED = True
        print("✅ S3 client initialized successfully.")
    except Exception as e:
        print(f"❌ Failed to initialize S3 client: {e}")
        S3_CLIENT = None
        S3_ENABLED = False
else:
    if aws_config: # Check if config was loaded but is empty/missing values
         print("⚠️  AWS credentials or bucket name missing/empty in aws_config.json. S3 sync disabled.")
    else:
         print("⚠️  aws_config.json not found or could not be loaded. S3 sync disabled.")
    S3_CLIENT = None
    S3_ENABLED = False


# --- Periodic S3 Sync Function (Runs every 5s, Minimal Output) ---
def periodic_sync_to_s3():
    """
    Background task to sync the DATABASE_DIR to S3 every 5 seconds.
    Files are uploaded under the S3_TTD_FOLDER prefix.
    Provides minimal console output (only summary per cycle).
    """
    local_db_dir = DATABASE_DIR
    s3_client = S3_CLIENT
    bucket = BUCKET_NAME
    s3_folder_prefix = S3_TTD_FOLDER

    print(f"🔄 S3 Periodic Sync Thread Started. Syncing '{local_db_dir}' to s3://{bucket}/{s3_folder_prefix} every 5 seconds.")

    while True: # Infinite loop for periodic sync
        if s3_client and S3_ENABLED:
            try:
                sync_start_time = time.time()
                files_synced = 0
                errors = 0

                # Walk through the local database directory
                for root, dirs, files in os.walk(local_db_dir):
                    for file in files:
                        try:
                            local_path = os.path.join(root, file)
                            # Calculate the relative path for the S3 key
                            rel_path = os.path.relpath(local_path, local_db_dir).replace("\\", "/")
                            s3_key = f"{s3_folder_prefix}{rel_path}"

                            if os.path.exists(local_path): # Safety check
                                s3_client.upload_file(local_path, bucket, s3_key)
                                # --- Minimal Output: Comment out individual file logs ---
                                # print(f"  ✅ Uploaded: {local_path} -> s3://{bucket}/{s3_key}")
                                files_synced += 1
                            else:
                                # --- Minimal Output: Comment out individual file logs ---
                                # print(f"  ⚠️  Skipped (not found): {local_path}")
                                pass
                        except Exception as file_error:
                            errors += 1
                            # --- Minimal Output: Comment out individual file logs ---
                            # print(f"  ❌ Error uploading {local_path}: {file_error}")
                            pass # Suppress individual file errors in minimal mode

                sync_end_time = time.time()
                # Provide only the summary message per cycle
                print(f"🔄 S3 Sync Cycle Complete ({files_synced} files uploaded, {errors} errors in {sync_end_time - sync_start_time:.2f}s).")

            except Exception as cycle_error:
                print(f"❌ S3 Sync Error during cycle: {cycle_error}")
        else:
            print("🔒 S3 Sync: Paused - S3 client not configured or disabled.")

        # Sleep for 5 seconds before the next sync attempt
        time.sleep(5)


# --- Start the Periodic Background Sync Thread ---
# Ensure the thread starts only once across module reloads
if S3_ENABLED and not getattr(periodic_sync_to_s3, '_thread_started', False):
    try:
        # Run the periodic sync function in a separate daemon thread
        sync_thread = threading.Thread(target=periodic_sync_to_s3, daemon=True, name="Periodic-TTD-S3Sync")
        sync_thread.start()
        # Mark the function to prevent re-starting the thread
        setattr(periodic_sync_to_s3, '_thread_started', True)
        print("🚀 Periodic TTD S3 sync background thread started.")
    except Exception as e:
        print(f"❌ Failed to start periodic S3 sync thread: {e}")
elif not S3_ENABLED:
    print("⏭️  Periodic S3 sync NOT started: S3 is disabled or not configured.")
else:
     print("ℹ️  Periodic S3 sync thread already marked as started.")

# ... (rest of your existing utility functions) ...


def count_unique_aadhar_numbers():
    file_paths = {
        "ssd_registration.csv": os.path.join(BASE_DIR, "ssd_registration.csv"),
        "sd_registration.csv": os.path.join(BASE_DIR, "sd_registration.csv")
    }
    counts = {}
    for file_name, file_path in file_paths.items():
        try:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path, dtype={"Aadhar": str})
                counts[file_name] = df["Aadhar"].nunique()
            else:
                counts[file_name] = 0
        except Exception as e:
            counts[file_name] = 0
            print(f"Error reading {file_name}: {e}")
    return counts

def save_face(image, aadhar, ticket_type, scale_factor=1.2):
    try:
        if isinstance(image, str):
            image = cv2.imread(image)
        if image is None:
            print("Error: Could not load image in save_face.")
            return False

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            print("No face detected!")
            return False
        if len(faces) > 1:
            print("Multiple faces detected, saving the first face detected.")

        (x, y, w, h) = faces[0]
        dx = int(w * (scale_factor - 1) / 2)
        dy = int(h * (scale_factor - 1) / 2)
        x = max(x - dx, 0)
        y = max(y - dy, 0)
        w = min(w + 2 * dx, image.shape[1] - x)
        h = min(h + 2 * dy, image.shape[0] - y)

        face = image[y:y + h, x:x + w]
        resized_face = cv2.resize(face, (640, 640))

        ticket_prefix = "SSD" if ticket_type.upper() == "SSD" else "SD"
        image_path = os.path.join(IMAGES_DIR, f"{aadhar}_{ticket_prefix}.jpg")
        success = cv2.imwrite(image_path, resized_face)
        if success:
             validation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
             update_validation_time(aadhar, validation_time)
        return success
    except Exception as e:
        print(f"Error in save_face: {e}")
        return False

def calculate_darasana_time(ticket_type):
    if ticket_type not in ['SSD', 'SD']:
        print(f"Invalid ticket type '{ticket_type}' received. Defaulting to 'SSD'.")
        ticket_type = 'SSD'

    now = datetime.now()
    if ticket_type == 'SSD':
        base_darasana_time = now + timedelta(hours=1)
    elif ticket_type == 'SD':
        base_darasana_time = now + timedelta(hours=3)

    try:
        if os.path.exists(DATA_FILE):
            df = pd.read_csv(DATA_FILE, dtype={"Aadhar": str})
            count = df["Aadhar"].nunique()
        else:
            count = 0
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        count = 0

    print(count)
    counts = count_unique_aadhar_numbers()
    print(counts)
    additional_time = timedelta(seconds=count * 20)
    print("additional_time", additional_time)
    print("base_darasana_time", base_darasana_time)
    final_darasana_time = base_darasana_time + additional_time
    print("final_darasana_time", final_darasana_time)
    return final_darasana_time.strftime("%Y-%m-%d %H:%M:%S")

def save_registration(name, aadhar, mobile, action, ticket_type, validation_time=None):
    now = datetime.now()
    date, time_str = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
    darasana_time_str = calculate_darasana_time(ticket_type)
    validation_time_str = validation_time if validation_time else ""

    main_data_file = os.path.join(BASE_DIR, "registration_data.csv")
    data_file = os.path.join(BASE_DIR, "ssd_registration.csv") if ticket_type.upper() == "SSD" else os.path.join(BASE_DIR, "sd_registration.csv")

    columns = ["Aadhar", "Name", "Mobile", "Date", "Time", "Action", "Darasana Time", "Validation Time"]

    for file in [main_data_file, data_file]:
        if not os.path.exists(file):
            pd.DataFrame(columns=columns).to_csv(file, index=False)

    new_entry = pd.DataFrame([{
        "Aadhar": aadhar,
        "Name": name,
        "Mobile": mobile,
        "Date": date,
        "Time": time_str,
        "Action": action,
        "Darasana Time": darasana_time_str,
        "Validation Time": validation_time_str
    }])

    for file in [main_data_file, data_file]:
        try:
            new_entry.to_csv(file, mode='a', header=False, index=False)
            print(f"Data saved to {file} successfully.")
        except Exception as e:
            print(f"Error saving to {file}: {e}")

    return darasana_time_str

def send_registration_message(mobile, darasana_time):
    try:
        now = datetime.now()
        if len(mobile) == 10 and mobile.isdigit():
            # pywhatkit.sendwhatmsg_instantly(f"+91{mobile}", f"Your Darasana time slot is on {darasana_time}.")
            print(f"WhatsApp message sent to {mobile}. (Simulated)")
        else:
            print("Invalid mobile number.")
    except Exception as e:
        print(f"Failed to send WhatsApp message: {str(e)}")

def generate_qr_code(aadhar, name, darasana_time, mobile):
    qr_data = {
        "Aadhar": aadhar,
        "Name": name,
        "Darasana Time": darasana_time,
        "Mobile": mobile,
    }
    qr_data_str = json.dumps(qr_data) # Use JSON for better structure
    qr = qrcode.QRCode()
    qr.add_data(qr_data_str)
    qr.make(fit=True)
    img = qr.make_image(fill='black', back_color='white').resize((320, 320))
    qr_path = os.path.join(QRCODES_DIR, f"{aadhar}.png")
    img.save(qr_path)
    return f"qrcodes/{aadhar}.png"

def is_aadhar_registered_recently(aadhar):
    DATA_FILE = os.path.join(BASE_DIR, "registration_data.csv")
    if not os.path.exists(DATA_FILE):
        return False, False, False

    df = pd.read_csv(DATA_FILE, dtype={"Aadhar": str})
    df = df[df["Aadhar"] == aadhar]

    if df.empty:
        print(f"Aadhar {aadhar} not found in the registration data.")
        return False, False, False

    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors='coerce').dt.date
    today_date = datetime.today().date()
    past_24_hours_date = today_date - timedelta(days=1)
    past_month_date = today_date - timedelta(days=30)
    past_3_months_date = today_date - timedelta(days=90)

    past_24_hours = not df[df["Date"] >= past_24_hours_date].empty and df[df["Date"] >= past_24_hours_date].shape[0] > 1
    past_month = not df[df["Date"] >= past_month_date].empty and df[df["Date"] >= past_month_date].shape[0] > 1
    past_3_months = not df[df["Date"] >= past_3_months_date].empty and df[df["Date"] >= past_3_months_date].shape[0] > 1

    return past_24_hours, past_month, past_3_months

def allocate_queue_number(ticket_type):
    SSD_COMPARTMENTS = 4
    SD_COMPARTMENTS = 10
    SSD_COMPARTMENT_CAPACITY = 6
    SD_COMPARTMENT_CAPACITY = 2

    ssd_file_path = os.path.join(BASE_DIR, "ssd_registration.csv")
    sd_file_path = os.path.join(BASE_DIR, "sd_registration.csv")

    if ticket_type.upper() == "SSD":
        if os.path.exists(ssd_file_path):
            df_ssd = pd.read_csv(ssd_file_path)
            total_ssd_people = len(df_ssd) + 1
        else:
            total_ssd_people = 1
        compartment_number_ssd = (total_ssd_people - 1) // SSD_COMPARTMENT_CAPACITY + 1
        if compartment_number_ssd > SSD_COMPARTMENTS:
            raise ValueError("All SSD compartments are full!")
        return compartment_number_ssd
    elif ticket_type.upper() == "SD":
        if os.path.exists(sd_file_path):
            df_sd = pd.read_csv(sd_file_path)
            total_sd_people = len(df_sd) + 1
        else:
            total_sd_people = 1
        compartment_number_sd = (total_sd_people - 1) // SD_COMPARTMENT_CAPACITY + 1
        if compartment_number_sd > SD_COMPARTMENTS:
            raise ValueError("All SD compartments are full!")
        return compartment_number_sd + SSD_COMPARTMENTS
    else:
        raise ValueError("Invalid ticket type! Must be 'SSD' or 'SD'.")

def is_aadhar_exists(aadhar):
    try:
        # Check main file
        df_main = pd.read_csv(os.path.join(BASE_DIR, "registration_data.csv"), dtype={"Aadhar": str})
        if aadhar in df_main['Aadhar'].values:
            return True
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass
    except Exception as e:
        print(f"Error checking Aadhar in main file: {e}")

    # Check SSD file
    try:
        df_ssd = pd.read_csv(os.path.join(BASE_DIR, "ssd_registration.csv"), dtype={"Aadhar": str})
        if aadhar in df_ssd['Aadhar'].values:
            return True
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass
    except Exception as e:
         print(f"Error checking Aadhar in SSD file: {e}")

    # Check SD file
    try:
        df_sd = pd.read_csv(os.path.join(BASE_DIR, "sd_registration.csv"), dtype={"Aadhar": str})
        if aadhar in df_sd['Aadhar'].values:
            return True
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass
    except Exception as e:
         print(f"Error checking Aadhar in SD file: {e}")

    return False

def save_validation_image(img, aadhar_validate, ticket_type, scale_factor=1.2):
    """Save the validation image with Aadhar and ticket type."""
    try:
        if isinstance(img, str):
            img = cv2.imread(img)
        if img is None:
            print("Error: Could not load image in save_validation_image.")
            return None

        resized_img = cv2.resize(img, (640, 640))
        ticket_prefix = "SSD" if ticket_type.upper() == "SSD" else "SD"
        validation_image_filename = f"{aadhar_validate}_{ticket_prefix}_validation.jpg"
        validation_image_path = os.path.join(VALIDATION_IMAGES_DIR, validation_image_filename)
        success = cv2.imwrite(validation_image_path, resized_img)
        if success:
            print(f"Validation image saved at: {validation_image_path}")
            return validation_image_path
        else:
            print(f"Failed to save validation image at: {validation_image_path}")
            return None
    except Exception as e:
        print(f"Error saving validation image: {e}")
        return None

def update_validation_time(aadhar_validate, validation_time):
    main_data_file = os.path.join(BASE_DIR, "registration_data.csv")
    try:
        df = pd.read_csv(main_data_file, dtype={"Aadhar": str})
        if aadhar_validate in df['Aadhar'].values:
            df.loc[df['Aadhar'] == aadhar_validate, 'Validation Time'] = validation_time
            df.to_csv(main_data_file, index=False)
    except Exception as e:
        print(f"Error updating validation time in main CSV: {e}")

    for ticket_type in ["SSD", "SD"]:
        ticket_data_file = os.path.join(BASE_DIR, f"{ticket_type.lower()}_registration.csv")
        if os.path.exists(ticket_data_file):
            try:
                df_ticket = pd.read_csv(ticket_data_file, dtype={"Aadhar": str})
                if aadhar_validate in df_ticket['Aadhar'].values:
                    df_ticket.loc[df_ticket['Aadhar'] == aadhar_validate, 'Validation Time'] = validation_time
                    df_ticket.to_csv(ticket_data_file, index=False)
            except Exception as e:
                 print(f"Error updating validation time in {ticket_data_file}: {e}")

def find_aadhar_image(aadhar):
    try:
        image_files = os.listdir(IMAGES_DIR)
        matched_images = [file for file in image_files if file.startswith(f"{aadhar}_")]
        if matched_images:
            matched_image_name = matched_images[0]
            print(matched_image_name)
            return os.path.join(IMAGES_DIR, matched_image_name)
        else:
            print("No image found for the given Aadhar number.")
            return None
    except Exception as e:
        print(f"Error finding Aadhar image: {e}")
        return None

# def compare_faces(captured_img_path, aadhar_validate, ticket_type):
#     try:
#         saved_image_path = find_aadhar_image(aadhar_validate)
#         if not saved_image_path:
#             return False, "No stored image found for this Aadhar."

#         captured_image = cv2.imread(captured_img_path)
#         saved_image = cv2.imread(saved_image_path)

#         if captured_image is None:
#             return False, f"Error loading captured image from {captured_img_path}"
#         if saved_image is None:
#             return False, f"Error loading saved image from {saved_image_path}"

#         print("Images loaded successfully for comparison.")

#         result = DeepFace.verify(
#             captured_img_path,
#             saved_image_path,
#             model_name='ArcFace',
#             detector_backend='opencv',
#             enforce_detection=False
#         )
#         print(f"Verification result: {result}")

#         if result["verified"]:
#             validation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#             update_validation_time(aadhar_validate, validation_time)
#             return True, "Face validation successful! Identity verified."
#         else:
#             return False, "Face validation failed. Identity could not be verified."
#     except Exception as e:
#         error_msg = f"An error occurred during face validation: {str(e)}"
#         print(error_msg)
#         print(f"Detailed error: {e}")
#         return False, error_msg

# utils.py

# ... (other imports and code) ...

def compare_faces(captured_img_path, aadhar_validate, ticket_type):
    try:
        saved_image_path = find_aadhar_image(aadhar_validate)
        if not saved_image_path:
            return False, "No stored image found for this Aadhar."

        captured_image = cv2.imread(captured_img_path)
        saved_image = cv2.imread(saved_image_path)

        if captured_image is None:
            return False, f"Error loading captured image from {captured_img_path}"
        if saved_image is None:
            return False, f"Error loading saved image from {saved_image_path}"

        print("Images loaded successfully for comparison.")

        # Perform verification using ArcFace
        result = DeepFace.verify(
            captured_img_path,
            saved_image_path,
            model_name='ArcFace',         # Model used
            detector_backend='opencv',    # Backend for face detection
            enforce_detection=False,      # Don't fail if no face detected by detector (verification might still work)
            # distance_metric='cosine'    # Default for ArcFace, usually 'cosine' or 'euclidean_l2'. Can be specified if needed.
        )
        print(f"Verification raw result: {result}")

        # --- Threshold-based Verification ---
        # ArcFace typically uses cosine distance. Lower values mean more similar.
        # You might need to experiment to find the optimal threshold for your use case.
        # A common starting point for ArcFace cosine distance is around 0.5 to 0.6.
        # Let's set a relatively strict threshold:
        ARCFACE_DISTANCE_THRESHOLD = 0.55 # Adjust this value as needed

        is_verified_by_model = result.get("verified", False)
        verification_distance = result.get("distance", 1.0) # Default to max distance if not found

        print(f"Model's Verification Decision: {is_verified_by_model}")
        print(f"Calculated Distance: {verification_distance:.4f}")
        print(f"Distance Threshold: {ARCFACE_DISTANCE_THRESHOLD}")

        # Our custom logic: Check BOTH the model's decision AND the distance threshold
        # The model's 'verified' flag often already uses a threshold, but we can be more explicit or stricter.
        if is_verified_by_model and verification_distance < ARCFACE_DISTANCE_THRESHOLD:
            # --- Verification Successful ---
            validation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            update_validation_time(aadhar_validate, validation_time)
            success_msg = f"Face validation successful! Identity verified. (Distance: {verification_distance:.4f})"
            print(success_msg)
            return True, success_msg
        else:
            # --- Verification Failed ---
            # Provide a more detailed reason
            if not is_verified_by_model:
                failure_reason = "Model verification flag is False."
            elif verification_distance >= ARCFACE_DISTANCE_THRESHOLD:
                failure_reason = f"Distance ({verification_distance:.4f}) exceeds threshold ({ARCFACE_DISTANCE_THRESHOLD})."
            else:
                failure_reason = "Unknown reason."

            failure_msg = f"Face validation failed. {failure_reason} (Distance: {verification_distance:.4f})"
            print(failure_msg)
            return False, failure_msg

    except Exception as e:
        error_msg = f"An error occurred during face validation: {str(e)}"
        print(error_msg)
        print(f"Detailed error: {e}")
        # Optionally, log the traceback for debugging
        # import traceback
        # print(traceback.format_exc())
        return False, error_msg

# ... (rest of utils.py) ...

def decode_qr(file_path):
    try:
        img = cv2.imread(file_path)
        if img is None:
            print("Could not read QR image file.")
            return None
        detector = cv2.QRCodeDetector()
        data, _, _ = detector.detectAndDecode(img)
        if data:
            print(f"Decoded QR data: {data}")
            return data
        else:
            print("Could not decode QR code.")
            return None
    except Exception as e:
        print(f"Error decoding QR: {e}")
        return None

def extract_details(decoded_data):
    try:
        try:
            data_dict = json.loads(decoded_data)
        except json.JSONDecodeError:
            try:
                data_dict = ast.literal_eval(decoded_data)
            except (ValueError, SyntaxError):
                print("Invalid data format in QR code.")
                return None, None
        aadhar = data_dict.get('Aadhar')
        ticket_type = data_dict.get('ticket_type') or data_dict.get('Ticket Type', 'SSD')
        return aadhar, ticket_type
    except Exception as e:
        print(f"Error extracting details: {str(e)}")
        return None, None
