import cv2
import os
import numpy as np
from datetime import datetime
import face_recognition
from flask import Flask, render_template, request, redirect, url_for, session, Response
from database import create_connection

app = Flask(__name__)
app.secret_key = "supersecretkey"

# --- GLOBAL STATE (dict for thread safety) ---
state = {
    "scanning_active": False,
    "selected_subject": "Maths",
}
present_marked = set()
present_names = set()

# --- LOAD DATASET ---
# Handles both flat files (dataset/Nayana Venu.jpeg)
# and subfolders (dataset/Nayana/1.jpg) — folder name used as student name
known_names = []
known_encodings = []
dataset_path = "dataset"

def load_image_encoding(img_path, student_name):
    img = cv2.imread(img_path)
    if img is None:
        print(f"[!] Could not read image: {img_path}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(img_rgb)
    if encodings:
        known_names.append(student_name)
        known_encodings.append(encodings[0])
        print(f"[+] Loaded: {student_name}")
    else:
        print(f"[!] No face found in: {img_path}")

if os.path.exists(dataset_path):
    for entry in os.listdir(dataset_path):
        entry_path = os.path.join(dataset_path, entry)
        if os.path.isdir(entry_path):
            student_name = entry
            for file in os.listdir(entry_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    load_image_encoding(os.path.join(entry_path, file), student_name)
        elif entry.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            student_name = os.path.splitext(entry)[0]
            load_image_encoding(entry_path, student_name)
    if known_names:
        print(f"[+] Dataset ready: {len(set(known_names))} students")
    else:
        print("[!] No faces found in dataset")
else:
    print("[!] Dataset folder not found")

# Camera opened once globally — prevents multiple instances on page reload
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("[+] System initialized successfully!")


# --- PERIOD DETECTION ---
def get_current_period():
    now = datetime.now().time()
    if now >= datetime.strptime("09:00", "%H:%M").time() and now < datetime.strptime("10:00", "%H:%M").time():
        return "P1"
    elif now >= datetime.strptime("10:00", "%H:%M").time() and now < datetime.strptime("11:00", "%H:%M").time():
        return "P2"
    elif now >= datetime.strptime("11:00", "%H:%M").time() and now < datetime.strptime("12:00", "%H:%M").time():
        return "P3"
    elif now >= datetime.strptime("13:00", "%H:%M").time() and now < datetime.strptime("14:00", "%H:%M").time():
        return "P4"
    return "P5"  # Default for testing outside class hours


# --- ATTENDANCE LOGIC ---
def mark_attendance(name):
    global present_names, present_marked
    period = get_current_period()
    now = datetime.now()
    hour_key = now.strftime("%Y-%m-%d-%H")
    key = f"{name}_{hour_key}_{state['selected_subject']}"

    if key in present_marked:
        return

    conn = create_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO attendance (name, date, period, subject, time)
        VALUES (?, ?, ?, ?, ?)
    """, (name, now.strftime("%Y-%m-%d"), period, state['selected_subject'], now.strftime("%H:%M:%S")))
    conn.commit()
    conn.close()

    present_marked.add(key)
    present_names.add(name)
    print(f"[+] Marked: {name} | Subject: {state['selected_subject']} | Period: {period}")


# --- VIDEO STREAMING ---
def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        # face_recognition uses RGB, OpenCV uses BGR
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.5, fy=0.5)

        face_locations = face_recognition.face_locations(small_frame)
        face_encodings = face_recognition.face_encodings(small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            top *= 2; right *= 2; bottom *= 2; left *= 2

            name = "Unknown"
            confidence = 0.0

            if known_encodings:
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                best_idx = int(np.argmin(face_distances))
                best_distance = face_distances[best_idx]

                if best_distance < 0.5:
                    name = known_names[best_idx]
                    confidence = round((1 - best_distance) * 100, 1)

            if state['scanning_active'] and name != "Unknown":
                mark_attendance(name)
                label = f"RECORDED: {name} ({confidence}%)"
                color = (0, 255, 0)
            else:
                label = f"{name} ({confidence}%)" if name != "Unknown" else "Unknown"
                color = (0, 255, 0) if name != "Unknown" else (100, 100, 100)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, label, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# --- WEB ROUTES ---
@app.route('/')
def home():
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    id_num, pw = request.form['id_number'], request.form['password']
    if id_num == "admin" and pw == "123":
        session.update({'role': 'admin', 'username': 'admin'})
        return redirect(url_for('admin'))
    return "Invalid Login"

@app.route('/admin')
def admin():
    if session.get('role') != 'admin':
        return redirect('/')
    return render_template('admin_dashboard.html')

@app.route('/attendance')
def attendance():
    if 'role' not in session:
        return redirect('/')
    return render_template('attendance.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/scanner_control')
def scanner_control():
    state['scanning_active'] = (request.args.get('status') == 'start')
    print(f"[*] Scanner {'STARTED' if state['scanning_active'] else 'STOPPED'}")
    return "OK"

@app.route('/update_subject')
def update_subject():
    state['selected_subject'] = request.args.get('subject', 'Maths')
    present_marked.clear()
    present_names.clear()
    print(f"[*] Subject updated to: {state['selected_subject']}")
    return "OK"

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

@app.route('/profile')
def profile():
    if 'role' not in session:
        return redirect('/')
    if session['role'] == 'admin':
        return render_template('profile.html')
    elif session['role'] == 'student':
        return render_template('student_profile.html')

@app.route('/register')
def register_page():
    if session.get('role') != 'admin':
        return redirect('/')
    return render_template('register.html')

@app.route('/register', methods=['POST'])
def register():
    if session.get('role') != 'admin':
        return redirect('/')
    name = request.form.get('name', '').strip()
    image = request.files.get('image')
    if name and image:
        ext = os.path.splitext(image.filename)[1]
        save_path = os.path.join(dataset_path, f"{name}{ext}")
        image.save(save_path)
        print(f"[+] Registered new student: {name}")
    return redirect(url_for('admin'))

@app.route('/report')
def report():
    if session.get('role') != 'admin':
        return redirect('/')

    conn = create_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(DISTINCT date) FROM attendance")
    total_working_days = cursor.fetchone()[0]

    cursor.execute("SELECT DISTINCT name FROM attendance ORDER BY name")
    students = cursor.fetchall()

    student_data = []
    for (name,) in students:
        cursor.execute("SELECT COUNT(DISTINCT date) FROM attendance WHERE name = ?", (name,))
        present_days = cursor.fetchone()[0]
        absent_days = total_working_days - present_days
        attendance_percent = (present_days / total_working_days * 100) if total_working_days > 0 else 0
        student_data.append({
            'name': name,
            'present_days': present_days,
            'absent_days': absent_days,
            'attendance_percent': attendance_percent
        })

    conn.close()
    return render_template('report.html', students=student_data)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') == 'development'
    app.run(host='0.0.0.0', port=port, debug=debug)