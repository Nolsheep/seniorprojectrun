import os
import json
import time
import cv2
import requests
from ultralytics import YOLO
import paho.mqtt.client as mqtt

MODEL_PATH = "/home/nolsheep/pjrobotic/model/best.pt"
WEB_API_URL = "https://firedetect-production.up.railway.app/api/main_detect"

CAMERA_INDEX = 0
SAVE_DIR = "/home/nolsheep/pjrobotic/robot_comm/output_main"

DETECT_CLASSES = {"fire", "smoke"}
CONF_THRESHOLD = 0.50
COOLDOWN_SECONDS = 5

MQTT_BROKER = "localhost"   # ถ้า broker อยู่เครื่องเดียวกัน ใช้ localhost
MQTT_PORT = 1883
MQTT_TOPIC = "fire/alert"

# ----------------------------
# FPS / CAMERA SETTINGS
# ----------------------------
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 15
PROCESS_EVERY_N_FRAMES = 2   # detect ทุก 2 เฟรม
SHOW_FPS_LOG = True

os.makedirs(SAVE_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

# ----------------------------
# MQTT SETUP
# ----------------------------
mqtt_client = mqtt.Client()
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
mqtt_client.loop_start()


def extract_detection_details(result):
    detections = []

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    class_ids = boxes.cls.tolist()
    confidences = boxes.conf.tolist()

    for cls_id, conf in zip(class_ids, confidences):
        class_name = result.names[int(cls_id)]
        detections.append({
            "class_name": class_name,
            "confidence": round(float(conf) * 100, 2)
        })

    return detections


def extract_target_xy(result, frame_shape):
    """
    ดึงตำแหน่ง x,y แบบ normalized (0-1) ของเป้าหมาย fire/smoke
    เลือก object ที่ confidence สูงสุด
    """
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    h, w = frame_shape[:2]

    best_xy = None
    best_conf = 0.0

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = result.names[cls_id].lower()

        # เอาเฉพาะ fire/smoke
        if class_name not in DETECT_CLASSES:
            continue

        # ผ่าน threshold เท่านั้น
        if conf < CONF_THRESHOLD:
            continue

        if conf > best_conf:
            x1, y1, x2, y2 = box.xyxy[0]

            center_x = float((x1 + x2) / 2.0)
            center_y = float((y1 + y2) / 2.0)

            norm_x = center_x / w
            norm_y = center_y / h

            best_xy = (norm_x, norm_y)
            best_conf = conf

    return best_xy


def get_detection_status(detections):
    if not detections:
        return "ไม่พบวัตถุที่โมเดลตรวจจับได้"

    class_names_lower = [d["class_name"].lower() for d in detections]
    has_fire = "fire" in class_names_lower
    has_smoke = "smoke" in class_names_lower

    if has_fire and has_smoke:
        return "พบไฟและควัน"
    elif has_fire:
        return "พบไฟ"
    elif has_smoke:
        return "พบควัน"
    else:
        return "พบวัตถุอื่นที่โมเดลรู้จัก"


def build_summary_message(detections):
    if not detections:
        return "ระบบไม่พบวัตถุที่ตรงกับคลาสในโมเดลจากภาพนี้"

    total_objects = len(detections)
    unique_classes = sorted(set(d["class_name"] for d in detections))
    max_conf = max(d["confidence"] for d in detections)
    class_text = ", ".join(unique_classes)

    return (
        f"ตรวจพบวัตถุทั้งหมด {total_objects} รายการ | "
        f"คลาสที่พบ: {class_text} | "
        f"confidence สูงสุด: {max_conf}%"
    )


def save_images(frame, plotted_frame):
    ts = time.strftime("%Y%m%d_%H%M%S")
    raw_path = os.path.join(SAVE_DIR, f"raw_{ts}.jpg")
    result_path = os.path.join(SAVE_DIR, f"result_{ts}.jpg")

    cv2.imwrite(raw_path, frame)
    cv2.imwrite(result_path, plotted_frame)

    return raw_path, result_path


def send_to_web(raw_path, result_path, detections, status, summary_message):
    max_confidence = max([d["confidence"] for d in detections], default=0)

    with open(raw_path, "rb") as f_raw, open(result_path, "rb") as f_result:
        files = {
            "raw_image": (os.path.basename(raw_path), f_raw, "image/jpeg"),
            "result_image": (os.path.basename(result_path), f_result, "image/jpeg"),
        }

        data = {
            "detections_json": json.dumps(detections, ensure_ascii=False),
            "status": status,
            "summary_message": summary_message,
            "max_confidence": str(max_confidence),
        }

        response = requests.post(WEB_API_URL, files=files, data=data, timeout=60)
        response.raise_for_status()
        return response.json()


def publish_mqtt(case_id, target_xy):
    """
    ส่งเฉพาะ x,y + timestamp + case_id ให้หุ่นยนต์
    """
    x, y = target_xy

    payload = {
        "case_id": case_id,
        "x": round(x, 4),
        "y": round(y, 4),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    mqtt_client.publish(MQTT_TOPIC, json.dumps(payload))
    print("MQTT sent:", payload)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("เปิดกล้องไม่ได้")

    # ----------------------------
    # CAMERA SETTINGS
    # ----------------------------
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Camera opened: index={CAMERA_INDEX}")
    print(f"Requested resolution: {FRAME_WIDTH}x{FRAME_HEIGHT}")
    print(f"Actual resolution: {int(actual_width)}x{int(actual_height)}")
    print(f"Requested FPS: {CAMERA_FPS}")
    print(f"Actual camera FPS: {actual_fps:.2f}")
    print(f"Process every N frames: {PROCESS_EVERY_N_FRAMES}")

    last_sent_time = 0
    frame_count = 0

    # สำหรับวัด effective detect FPS
    fps_start_time = time.time()
    fps_frame_counter = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("อ่านภาพจากกล้องไม่ได้")
                time.sleep(0.2)
                continue

            frame_count += 1

            # ข้ามบางเฟรมเพื่อลดภาระการ detect
            if frame_count % PROCESS_EVERY_N_FRAMES != 0:
                continue

            results = model(frame)
            result = results[0]

            detections = extract_detection_details(result)
            target_xy = extract_target_xy(result, frame.shape)
            plotted = result.plot()

            # วัด effective detect FPS
            fps_frame_counter += 1
            elapsed = time.time() - fps_start_time
            if SHOW_FPS_LOG and elapsed >= 1.0:
                current_fps = fps_frame_counter / elapsed
                print(f"effective detect FPS: {current_fps:.2f}")
                fps_start_time = time.time()
                fps_frame_counter = 0

            print("detections:", detections)
            print("target_xy:", target_xy)

            now = time.time()

            # ถ้ายังไม่เจอ fire/smoke ที่ผ่าน threshold ให้ข้าม
            if target_xy is None:
                continue

            # กันส่งถี่เกินไป
            if now - last_sent_time < COOLDOWN_SECONDS:
                continue

            status = get_detection_status(detections)
            summary_message = build_summary_message(detections)

            raw_path, result_path = save_images(frame, plotted)

            print("sending to web...")
            print("raw_path:", raw_path)
            print("result_path:", result_path)
            print("status:", status)
            print("summary_message:", summary_message)

            try:
                web_response = send_to_web(raw_path, result_path, detections, status, summary_message)
                print("web response:", web_response)

                # ดึง case_id จากเว็บ
                case_id = web_response.get("case_id")

                # ส่ง MQTT ต่อไปให้หุ่นยนต์ (เฉพาะ x,y,time)
                publish_mqtt(case_id, target_xy)

                last_sent_time = now

            except Exception as e:
                print("send_to_web error:", e)

    finally:
        cap.release()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()


if __name__ == "__main__":
    main()