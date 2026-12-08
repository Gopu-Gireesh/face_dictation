import cv2


def main():
    # Load the Haar Cascade file included with OpenCV.
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"Error: Could not load the face cascade file: {cascade_path}")
        return

    # Open the default webcam (camera index 0).
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Error: Could not open the webcam.")
        camera.release()
        return

    try:
        while True:
            # Read one frame from the webcam; stop if reading fails.
            success, frame = camera.read()
            if not success:
                print("Error: Could not read a frame from the webcam.")
                break

            # Detect faces in grayscale, then draw boxes on the color frame.
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )
            for x, y, width, height in faces:
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    (0, 255, 0),
                    2,
                )

            # Show the live video and quit when the user presses q.
            cv2.imshow("Simple Face Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the camera and close OpenCV windows.
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()