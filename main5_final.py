import cv2
import face_recognition
import csv
from datetime import datetime

# ==========================
# ATTENDANCE FUNCTION
# ==========================
def mark_attendance(name):

    with open("attendance.csv", "a", newline="") as file:

        writer = csv.writer(file)

        now = datetime.now()

        date = now.strftime("%Y-%m-%d")
        time = now.strftime("%H:%M:%S")

        writer.writerow([name, date, time])

        print(f"Attendance Marked: {name}")


# ==========================
# LOAD KNOWN FACE
# ==========================
known_image = face_recognition.load_image_file(
    r"C:\Users\Jagathchandran\OneDrive\Pictures\Camera Roll\WIN_20260501_09_11_29_Pro.jpg"
)

known_encoding = face_recognition.face_encodings(
    known_image
)[0]

name = "Jagachandran"

# To avoid duplicate attendance
marked_names = []

# ==========================
# OPEN WEBCAM
# ==========================
cap = cv2.VideoCapture(0)

while True:

    # Read frame
    ret, frame = cap.read()

    if not ret:
        print("Unable to access camera")
        break

    # Convert BGR → RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect faces
    locations = face_recognition.face_locations(rgb)

    # Generate encodings
    encodings = face_recognition.face_encodings(
        rgb,
        locations
    )

    # Process every face
    for (top, right, bottom, left), face_encoding in zip(
        locations,
        encodings
    ):

        # Compare face
        match = face_recognition.compare_faces(
            [known_encoding],
            face_encoding
        )[0]

        if match:

            label = name
            color = (0, 255, 0)

            # Mark attendance only once
            if label not in marked_names:

                mark_attendance(label)

                marked_names.append(label)

        else:

            label = "Unknown"
            color = (0, 0, 255)

        # Draw rectangle
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            color,
            2
        )

        # Display name
        cv2.putText(
            frame,
            label,
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    # Show output
    cv2.imshow(
        "AI Attendance System",
        frame
    )

    # Press J to exit
    if cv2.waitKey(1) == ord('j'):
        break

# ==========================
# CLEANUP
# ==========================
cap.release()
cv2.destroyAllWindows()