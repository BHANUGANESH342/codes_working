# app.py
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory, session
import os
import numpy as np
import cv2
import base64
from werkzeug.utils import secure_filename
from datetime import datetime
from utils import *

app = Flask(__name__)
app.secret_key = 'your_strong_secret_key_here_change_this'

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.before_request
def make_session_permanent():
    session.permanent = True

@app.route('/')
def index():
    current_year = datetime.now().year
    return render_template('index.html', current_year=current_year)


@app.route('/dashboard')
def dashboard():
    current_year = datetime.now().year
    stats = {}

    try:
        # --- Load Data ---
        reg_file = os.path.join(BASE_DIR, "registration_data.csv")
        ssd_file = os.path.join(BASE_DIR, "ssd_registration.csv")
        sd_file = os.path.join(BASE_DIR, "sd_registration.csv")

        if os.path.exists(reg_file):
            df_reg = pd.read_csv(reg_file, dtype={"Aadhar": str})
        else:
            df_reg = pd.DataFrame(columns=["Aadhar", "Name", "Mobile", "Date", "Time", "Action", "Darasana Time", "Validation Time"])

        # --- Calculate Statistics ---
        stats['total_registrations'] = len(df_reg)
        stats['unique_aadhars'] = df_reg['Aadhar'].nunique()

        # --- Registrations by Ticket Type ---
        ticket_counts = df_reg['Action'].value_counts() # Assuming 'Action' holds ticket type or use a dedicated column if available
        # If 'Action' isn't suitable, you might need a column like 'Ticket_Type' in your CSV
        # For now, let's assume 'Registration' actions are counted, and differentiate by file later if needed.
        # Or, if ticket type is embedded in filename or stored, adjust logic accordingly.
        # Simple count from specific files:
        stats['ssd_registrations'] = 0
        stats['sd_registrations'] = 0
        if os.path.exists(ssd_file):
            df_ssd = pd.read_csv(ssd_file, dtype={"Aadhar": str})
            stats['ssd_registrations'] = len(df_ssd)
        if os.path.exists(sd_file):
            df_sd = pd.read_csv(sd_file, dtype={"Aadhar": str})
            stats['sd_registrations'] = len(df_sd)


        # --- Validations ---
        # Count rows where 'Validation Time' is not empty/NaN
        validated_registrations = df_reg[df_reg['Validation Time'].notna() & (df_reg['Validation Time'] != '')]
        stats['total_validations'] = len(validated_registrations)

        # --- Average Darasana Time Calculation ---
        # This requires parsing datetime strings
        average_darasana_time_str = "N/A"
        if not df_reg.empty and 'Darasana Time' in df_reg.columns:
            # Convert 'Darasana Time' to datetime, errors='coerce' handles invalid formats
            df_reg['Darasana_Time_dt'] = pd.to_datetime(df_reg['Darasana Time'], format='%Y-%m-%d %H:%M:%S', errors='coerce')
            df_reg['Registration_Time_dt'] = pd.to_datetime(df_reg['Date'] + ' ' + df_reg['Time'], format='%Y-%m-%d %H:%M:%S', errors='coerce')

            # Drop rows with invalid dates for calculation
            df_valid_times = df_reg.dropna(subset=['Darasana_Time_dt', 'Registration_Time_dt'])

            if not df_valid_times.empty:
                # Calculate difference in seconds
                time_diffs = (df_valid_times['Darasana_Time_dt'] - df_valid_times['Registration_Time_dt']).dt.total_seconds()
                # Calculate average difference in seconds
                average_diff_seconds = time_diffs.mean()
                # Convert average seconds to a more readable format (HH:MM:SS)
                if not pd.isna(average_diff_seconds):
                    avg_timedelta = pd.Timedelta(seconds=average_diff_seconds)
                    # Format as HH:MM:SS
                    average_darasana_time_str = str(avg_timedelta).split('.')[0] # Remove microseconds

        stats['average_darasana_wait'] = average_darasana_time_str

        # --- Recent Activity (Optional: Last 5 registrations) ---
        stats['recent_registrations'] = df_reg.tail(5)[['Aadhar', 'Name', 'Date', 'Time', 'Darasana Time']].to_dict('records')

    except Exception as e:
        print(f"Error calculating dashboard stats: {e}")
        flash(f"Error loading dashboard data: {e}", "error")
        stats = {
            'total_registrations': 'Error',
            'unique_aadhars': 'Error',
            'ssd_registrations': 'Error',
            'sd_registrations': 'Error',
            'total_validations': 'Error',
            'average_darasana_wait': 'Error',
            'recent_registrations': []
        }

    return render_template('dashboard.html', stats=stats, current_year=current_year)



# --- Registration Routes ---
@app.route('/registration')
def registration():
    current_year = datetime.now().year
    return render_template('registration.html', current_year=current_year)

@app.route('/register/single', methods=['GET', 'POST'])
def register_single():
    current_year = datetime.now().year
    if request.method == 'POST':
        # Check if the user confirmed rewriting
        rewrite_confirmed = request.form.get('rewrite_confirmed') == 'true'
        
        ticket_type = request.form.get('ticket_type')
        name = request.form.get('name')
        aadhar = request.form.get('aadhar')
        mobile = request.form.get('mobile')
        
        # --- Strip whitespace for robustness ---
        if mobile:
            mobile = mobile.strip()

        errors = []
        if not ticket_type or ticket_type not in ['SSD', 'SD']:
            errors.append("Invalid ticket type selected.")
        if not name:
            errors.append("Name is required.")
        if not aadhar or len(aadhar) != 4 or not aadhar.isdigit():
            errors.append("Aadhar must be exactly 4 digits.")
        # --- Improved mobile validation ---
        if not mobile or len(mobile) != 10 or not mobile.isdigit():
             errors.append("Mobile must be exactly 10 digits.")

        if errors:
            for error in errors:
                flash(error, 'error')
            # Repopulate form fields on error
            return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)

        # --- Check for existing Aadhaar and handle rewrite logic ---
        if is_aadhar_exists(aadhar) and not rewrite_confirmed:
            # Fetch previous registration details
            previous_details = {}
            try:
                df_reg = pd.read_csv(DATA_FILE, dtype={"Aadhar": str})
                user_data = df_reg[df_reg["Aadhar"] == aadhar]
                if not user_data.empty:
                    # Get the latest entry for this Aadhaar
                    latest_entry = user_data.iloc[-1] 
                    previous_details = {
                        'name': latest_entry.get('Name', 'N/A'),
                        'mobile': latest_entry.get('Mobile', 'N/A'),
                        'date': latest_entry.get('Date', 'N/A'),
                        'time': latest_entry.get('Time', 'N/A'),
                        'darasana_time': latest_entry.get('Darasana Time', 'N/A'),
                        # Add more fields if needed
                    }
                else:
                    flash(f"Aadhar number {aadhar} is already registered, but details could not be retrieved.", 'warning')
            except Exception as e:
                flash(f"Error fetching previous registration details: {e}", 'error')
                # It's safer to prevent registration if we can't verify details
                # We can still show the confirmation prompt but indicate the error
                previous_details = {'error': str(e)}

            # If details were fetched (or attempted), show confirmation page
            if previous_details:
                 # Flash a message indicating details are shown
                 # The actual details will be passed to the template
                 # flash("Aadhar number already exists. Previous details are displayed below. Confirm to rewrite.", 'warning')
                 # Instead of flashing, we rely on the template logic
                 pass # Logic is handled by passing data to template
            else:
                 # If is_aadhar_exists is True but we couldn't fetch details for some reason,
                 # we might still want to be cautious. The template can handle this.
                 pass
            
            # Render the confirmation template, passing previous details
            return render_template(
                'register_single.html', 
                ticket_type=ticket_type, 
                name=name, 
                aadhar=aadhar, 
                mobile=mobile, 
                current_year=current_year,
                previous_details=previous_details, # Pass details to template
                show_rewrite_confirmation=True # Flag for template
            )
        # --- End of Aadhaar check and rewrite logic ---

        # If we reach here, either:
        # 1. Aadhaar doesn't exist, or
        # 2. User has confirmed rewrite (rewrite_confirmed is True)
        
        # --- Handle Aadhaar Image Capture (from Webcam) ---
        aadhaar_saved = False
        captured_aadhaar_data_url = request.form.get('captured_aadhaar_data_url')
        aadhaar_img_array = None

        if captured_aadhaar_data_url:
            try:
                header, encoded = captured_aadhaar_data_url.split(",", 1)
                image_data = base64.b64decode(encoded)
                nparr = np.frombuffer(image_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is not None and img.size > 0:
                    aadhaar_img_array = img
                else:
                    flash("Failed to decode the captured Aadhaar image.", 'error')
                    return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)
            except Exception as e:
                flash(f"Error processing captured Aadhaar image data: {e}", 'error')
                return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)
        else:
             flash("Aadhaar image capture is required.", 'error')
             return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)

        if aadhaar_img_array is not None:
            try:
                 resized_aadhaar_img = cv2.resize(aadhaar_img_array, (640, 640))
                 ticket_prefix = "SSD" if ticket_type == "SSD" else "SD"
                 aadhaar_image_filename = f"{aadhar}_{ticket_prefix}_aadhaar.jpg"
                 aadhaar_image_path = os.path.join(AADHAAR_IMAGES_DIR, aadhaar_image_filename)
                 success = cv2.imwrite(aadhaar_image_path, resized_aadhaar_img)
                 if success:
                     aadhaar_saved = True
                 else:
                     flash("Failed to save the captured Aadhaar image.", 'error')
            except Exception as e:
                 flash(f"Error saving Aadhaar image: {e}", 'error')
        
        if not aadhaar_saved:
             return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)

        # --- Handle Face Image Capture (from Webcam) ---
        face_saved = False
        captured_face_data_url = request.form.get('captured_face_data_url')
        face_img_array = None

        if captured_face_data_url:
            try:
                header, encoded = captured_face_data_url.split(",", 1)
                image_data = base64.b64decode(encoded)
                nparr = np.frombuffer(image_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is not None and img.size > 0:
                    face_img_array = img
                else:
                    flash("Failed to decode the captured face image.", 'error')
                    # Cleanup Aadhaar image if face capture fails
                    # aadhaar_image_path_to_cleanup = os.path.join(AADHAAR_IMAGES_DIR, f"{aadhar}_{ticket_prefix}_aadhaar.jpg")
                    # if os.path.exists(aadhaar_image_path_to_cleanup): os.remove(aadhaar_image_path_to_cleanup)
                    return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)
            except Exception as e:
                flash(f"Error processing captured face image data: {e}", 'error')
                # Cleanup Aadhaar image if face capture fails
                # if os.path.exists(aadhaar_image_path): os.remove(aadhaar_image_path)
                return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)
        else:
             flash("Face image capture is required.", 'error')
             # Cleanup Aadhaar image if face capture fails
             # if os.path.exists(aadhaar_image_path): os.remove(aadhaar_image_path)
             return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)

        if face_img_array is not None:
            face_saved = save_face(face_img_array, aadhar, ticket_type)
            if not face_saved:
                flash("Registration failed: Could not process/save the captured face image.", 'error')
                # Cleanup Aadhaar image if face saving fails
                # if os.path.exists(aadhaar_image_path): os.remove(aadhaar_image_path)
                return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)
        else:
             flash("No valid face image data received.", 'error')
             # Cleanup Aadhaar image if face data is missing
             # if os.path.exists(aadhaar_image_path): os.remove(aadhaar_image_path)
             return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)

        # --- Save Registration Data ---
        try:
            darasana_time = save_registration(name, aadhar, mobile, "Registration", ticket_type)
        except Exception as e:
            flash(f"Error saving registration data: {e}", 'error')
            # Cleanup images if registration data saving fails
            # if os.path.exists(aadhaar_image_path): os.remove(aadhaar_image_path)
            # face_image_path_for_cleanup = os.path.join(IMAGES_DIR, f"{aadhar}_{ticket_prefix}.jpg")
            # if os.path.exists(face_image_path_for_cleanup): os.remove(face_image_path_for_cleanup)
            return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)

        qr_code_path = generate_qr_code(aadhar, name, darasana_time, mobile)

        past_24_hours, past_month, past_3_months = is_aadhar_registered_recently(aadhar)
        try:
            compartment_number = allocate_queue_number(ticket_type)
        except ValueError as e:
            flash(str(e), 'error')
            # Cleanup images if queue allocation fails
            # if os.path.exists(aadhaar_image_path): os.remove(aadhaar_image_path)
            # if os.path.exists(os.path.join(IMAGES_DIR, f"{aadhar}_{ticket_prefix}.jpg")): os.remove(...)
            return render_template('register_single.html', ticket_type=ticket_type, name=name, aadhar=aadhar, mobile=mobile, current_year=current_year, rewrite_confirmed=rewrite_confirmed)

        session['receipt_data'] = {
            'name': name, 'aadhar': aadhar, 'darasana_time': darasana_time,
            'mobile': mobile, 'ticket_type': ticket_type, 'compartment_number': compartment_number,
            'past_24_hours': past_24_hours, 'past_month': past_month, 'past_3_months': past_3_months,
            'qr_code_path': qr_code_path
        }

        flash("Registration successful!", 'success')
        return redirect(url_for('show_receipt'))

    # GET request or initial load
    return render_template('register_single.html', current_year=current_year)
@app.route('/receipt')
def show_receipt():
    current_year = datetime.now().year
    receipt_data = session.pop('receipt_data', None)
    if not receipt_data:
        flash("No receipt data found.", 'error')
        return redirect(url_for('index'))
    return render_template('receipt.html', **receipt_data, current_year=current_year)

@app.route('/register/multiple', methods=['GET', 'POST'])
def register_multiple():
    current_year = datetime.now().year
    flash("Multiple registration is not yet implemented in this Flask version.", "info")
    return redirect(url_for('registration'))

# --- Validation Routes ---
@app.route('/validation')
def validation():
    current_year = datetime.now().year
    return render_template('validation.html', current_year=current_year)
# app.py (Relevant part of the validate_aadhar function)
@app.route('/validate/aadhar', methods=['GET', 'POST'])
def validate_aadhar():
    current_year = datetime.now().year
    if request.method == 'POST':
        ticket_type = request.form.get('ticket_type')
        aadhar_validate = request.form.get('aadhar')

        # Basic validation for Aadhaar number
        if not aadhar_validate or len(aadhar_validate) != 4 or not aadhar_validate.isdigit():
            flash("Aadhar must be exactly 4 digits.", 'error')
            return render_template('validate_aadhar.html', current_year=current_year)

        # Handle captured validation image from webcam
        validation_img_array = None
        captured_validate_data_url = request.form.get('captured_validate_data_url')

        if captured_validate_data_url:
            try:
                header, encoded = captured_validate_data_url.split(",", 1)
                image_data = base64.b64decode(encoded)
                nparr = np.frombuffer(image_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is not None and img.size > 0:
                    validation_img_array = img
                else:
                    flash("Failed to decode the captured validation image.", 'error')
                    return render_template('validate_aadhar.html', ticket_type=ticket_type, aadhar=aadhar_validate, current_year=current_year)
            except Exception as e:
                flash(f"Error processing captured validation image data: {e}", 'error')
                return render_template('validate_aadhar.html', ticket_type=ticket_type, aadhar=aadhar_validate, current_year=current_year)
        else:
            flash("Validation image capture is required.", 'error')
            return render_template('validate_aadhar.html', ticket_type=ticket_type, aadhar=aadhar_validate, current_year=current_year)

        if validation_img_array is not None:
            try:
                # Save the validation image with resizing
                resized_validation_img = cv2.resize(validation_img_array, (640, 640))
                ticket_prefix = "SSD" if ticket_type.upper() == "SSD" else "SD"
                validation_image_filename = f"{aadhar_validate}_{ticket_prefix}_validation.jpg"
                validation_image_path = os.path.join(VALIDATION_IMAGES_DIR, validation_image_filename)
                success = cv2.imwrite(validation_image_path, resized_validation_img)
                if success:
                    print(f"Validation image saved at: {validation_image_path}")
                else:
                    flash("Failed to save the captured validation image.", 'error')
                    return render_template('validate_aadhar.html', ticket_type=ticket_type, aadhar=aadhar_validate, current_year=current_year)
            except Exception as e:
                flash(f"Error saving validation image: {e}", 'error')
                return render_template('validate_aadhar.html', ticket_type=ticket_type, aadhar=aadhar_validate, current_year=current_year)

        # Compare the captured validation image with stored Aadhaar image
        try:
            is_valid, message = compare_faces(validation_image_path, aadhar_validate, ticket_type)
            if is_valid:
                flash(message, 'success')
                return redirect(url_for('result', title="Validation Success", message=message, success=True))
            else:
                flash(message, 'error')
                # Prompt the user to retry
                return render_template('validate_aadhar.html', ticket_type=ticket_type, aadhar=aadhar_validate, current_year=current_year)
        except Exception as e:
            flash(f"An error occurred during face validation: {str(e)}", 'error')
            return render_template('validate_aadhar.html', ticket_type=ticket_type, aadhar=aadhar_validate, current_year=current_year)

    return render_template('validate_aadhar.html', current_year=current_year)

@app.route('/validate/qr', methods=['GET', 'POST'])
def validate_qr():
    current_year = datetime.now().year
    if request.method == 'POST':
        decoded_data = None

        # Handle raw QR data from real-time scanner
        if 'captured_qr_data_url' in request.form and request.form['captured_qr_data_url']:
            decoded_data = request.form['captured_qr_data_url']
            print(f"Received QR data from scanner: {decoded_data[:50]}...")
        
        # Handle file upload
        elif 'qr_image' in request.files and request.files['qr_image'].filename != '':
            qr_file = request.files['qr_image']
            if qr_file and allowed_file(qr_file.filename):
                filename = secure_filename(qr_file.filename)
                qr_image_path = os.path.join(app.config['UPLOAD_FOLDER'], f"qr_temp_{filename}")
                qr_file.save(qr_image_path)

                decoded_data = decode_qr(qr_image_path)
                os.remove(qr_image_path)

                if decoded_data:
                    print(f"Decoded QR from file: {decoded_data[:50]}...")
                else:
                    flash("Could not decode QR code from uploaded image.", 'error')
                    return redirect(request.url)
            else:
                flash("Invalid QR code image file type.", 'error')
                return redirect(request.url)
        else:
            flash("No QR code data provided.", 'error')
            return redirect(request.url)

        # Process decoded data
        if decoded_data:
            aadhar_validate, ticket_type = extract_details(decoded_data)
            if aadhar_validate:
                return redirect(url_for('validate_aadhar') + f"?aadhar={aadhar_validate}&ticket_type={ticket_type}")
            else:
                flash("Could not extract valid data from QR code.", 'error')
        else:
            flash("Could not decode QR code.", 'error')

    return render_template('validate_qr.html', current_year=current_year)

@app.route('/qrcodes/<filename>')
def serve_qr_code(filename):
    return send_from_directory(QRCODES_DIR, filename)

@app.route('/result')
def result():
    current_year = datetime.now().year
    message = request.args.get('message', 'Operation completed.')
    success = request.args.get('success', 'true').lower() == 'true'
    title = request.args.get('title', 'Result')
    return render_template('result.html', title=title, message=message, success=success, current_year=current_year)

# --- Explicit Localhost Address Display ---
# ... (rest of your imports and code) ...

if __name__ == '__main__':
    # Ensure data directories exist
    os.makedirs("uploads", exist_ok=True) # For temporary uploads
    # You might want to run create_directories.py separately or call its function here
    # from create_directories import create_project_structure
    # create_project_structure() # Uncomment if you want it to run automatically

    # Print startup message directly before running the app
    print("\n" + "="*50)
    print(" Flask Application is Running! ")
    print("="*50)
    print(" Access the application in your browser at:")
    print("   - http://127.0.0.1:5000")
    print("   - http://localhost:5000")
    print("="*50 + "\n")

    print("Starting Flask application...")
    app.run(debug=True, host='127.0.0.1', port=5000) # Explicit host/port

