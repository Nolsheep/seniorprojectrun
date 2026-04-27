import os
import json
import time
import cv2
import requests
import paho.mqtt.client as mqtt
from ultralytics import YOLO

# ----------------------------
# CONFIG
# ----------------------------
MODEL_PATH = "/home/nolsheep/pjrobotic/model/best.pt"
WEB_API_URL = "https://firedetect-production.up.railway.app/api/robot_detect"

MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "fire/alert"

CAMERA_INDEX = 0
SAVE_DIR = "/home/nolsheep/pjrobotic/robot_comm/output_robot"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 15
CAMERA_WARMUP_FRAMES = 5

os.makedirs(SAVE_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

# ----------------------------
# HELPER
# ----------------------------
def extract_detection_details(result):
    detections = []

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = result.names[cls_id]

        detections.append({
            "class_name": class_name,
            "confidence": round(conf * 100, 2)
        })

    return detections


def get_detection_status(detections):
    if not detections:
        return "ไม่พบวัตถุ"

    names = [d["class_name"].lower() for d in detections]
    if "fire" in names and "smoke" in names:
        return "พบไฟและควัน"
    elif "fire" in names:
        return "พบไฟ"
    elif "smoke" in names:
        return "พบควัน"
    return "พบวัตถุอื่น"


def save_images(frame, plotted_frame):
    ts = time.strftime("%Y%m%d_%H%M%S")
    raw_path = os.path.join(SAVE_DIR, f"robot_raw_{ts}.jpg")
    result_path = os.path.join(SAVE_DIR, f"robot_result_{ts}.jpg")

    cv2.imwrite(raw_path, frame)
    cv2.imwrite(result_path, plotted_frame)

    return raw_path, result_path


def send_robot_result_to_web(case_id, raw_path, result_path, detections, status):
    with open(raw_path, "rb") as f_raw, open(result_path, "rb") as f_result:
        files = {
            "raw_image": (os.path.basename(raw_path), f_raw, "image/jpeg"),
            "result_image": (os.path.basename(result_path), f_result, "image/jpeg"),
        }

        data = {
            "case_id": str(case_id),
            "detections_json": json.dumps(detections, ensure_ascii=False),
            "status": status
        }

        response = requests.post(WEB_API_URL, files=files, data=data, timeout=60)
        response.raise_for_status()
        return response.json()


# ----------------------------
# ROBOT LOGIC (ใช้ x,y)
# ----------------------------
def decide_direction(x):
    if x < 0.4:
        return "LEFT"
    elif x > 0.6:
        return "RIGHT"
    else:
        return "FORWARD"


def move_robot(x, y):
    direction = decide_direction(x)

    print(f"[ROBOT] target x={x:.2f}, y={y:.2f}")
    print(f"[ROBOT] decision: {direction}")

    # placeholder movement
    time.sleep(2)
    print("[ROBOT] arrived")


# ----------------------------
# CAMERA
# ----------------------------
def capture_robot_image():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("เปิดกล้องไม่ได้")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    frame = None

    for _ in range(CAMERA_WARMUP_FRAMES):
        ret, temp = cap.read()
        if ret:
            frame = temp
        time.sleep(0.03)

    ret, final = cap.read()
    cap.release()

    if ret:
        frame = final

    if frame is None:
        raise RuntimeError("อ่านภาพไม่ได้")

    return frame


# ----------------------------
# PROCESS
# ----------------------------
def process_robot_case(payload):
    """
    รับ payload ใหม่: case_id, x, y, timestamp
    """
    try:
        case_id = int(payload["case_id"])
        x = float(payload["x"])
        y = float(payload["y"])
        ts = payload.get("timestamp", "-")
    except Exception as e:
        print("invalid payload:", payload, e)
        return

    print("\n=== NEW EVENT ===")
    print(f"case_id: {case_id}")
    print(f"x: {x}, y: {y}")
    print(f"time: {ts}")

    # 1) move robot
    move_robot(x, y)

    # 2) capture image
    frame = capture_robot_image()

    # 3) detect
    start = time.time()
    result = model(frame)[0]
    elapsed = time.time() - start

    print(f"[ROBOT] inference: {elapsed*1000:.2f} ms")

    plotted = result.plot()
    detections = extract_detection_details(result)
    status = get_detection_status(detections)

    print("[ROBOT] detections:", detections)
    print("[ROBOT] status:", status)

    # 4) save
    raw_path, result_path = save_images(frame, plotted)

    # 5) send to web
    try:
        res = send_robot_result_to_web(
            case_id,
            raw_path,
            result_path,
            detections,
            status
        )
        print("[ROBOT] web response:", res)
    except Exception as e:
        print("web error:", e)


# ----------------------------
# MQTT
# ----------------------------
def on_connect(client, userdata, flags, rc):
    print("MQTT connected:", rc)
    client.subscribe(MQTT_TOPIC)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode())
        process_robot_case(payload)
    except Exception as e:
        print("error:", e)


# ----------------------------
# MAIN
# ----------------------------
def main():
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message

    print("Connecting MQTT...")
    client.connect(MQTT_BROKER, MQTT_PORT, 60)

    print("Robot listener ready")
    client.loop_forever()


if __name__ == "__main__":
    main()