from flask import Flask, render_template, Response
import cv2
import time

app = Flask(__name__)

# เปลี่ยนได้ถ้ากล้องไม่ใช่ index 0
CAMERA_INDEX = 0

# เปิดกล้องครั้งเดียว
camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("เปิดกล้องไม่ได้")


def generate_frames():
    """
    อ่านภาพจากกล้องแล้วส่งออกเป็น MJPEG stream
    """
    while True:
        success, frame = camera.read()
        if not success:
            print("อ่านภาพจากกล้องไม่ได้")
            time.sleep(0.1)
            continue

        # เข้ารหัสเป็น jpg
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            print("แปลงภาพเป็น jpg ไม่ได้")
            continue

        frame_bytes = buffer.tobytes()

        # format MJPEG
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
        )


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)

