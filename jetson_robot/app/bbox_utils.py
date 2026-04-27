import os
import json
import time
import cv2
import requests
import paho.mqtt.client as mqtt

from ultralytics import YOLO

MODEL_PATH = "/home/nolsheep/pjrobotic/web/fire_web_app/model/best.pt"
WEB_API_URL = "http://127.0.0.1:5000/api/robot_detect"  # เปลี่ยนเป็น IP ของเครื่องเว็บจริง
MQTT_BROKER = "127.0.0.1"                               # เปลี่ยนเป็น broker จริง
MQTT_PORT = 1883
MQTT_TOPIC = "fire/alert"

CAMERA_INDEX = 0
SAVE_DIR = "/home/nolsheep/pjrobotic/robot_comm/output_robot"
os.makedirs(SAVE_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)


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


def send_robot_result_to_web(case_id, raw_path, result_path, detections, status, summary_message):
    max_confidence = max([d["confidence"] for d in detections], default=0)

    with open(raw_path, "rb") as f_raw, open(result_path, "rb") as f_result:
        files = {
            "raw_image": (os.path.basename(raw_path), f_raw, "image/jpeg"),
            "result_image": (os.path.basename(result_path), f_result, "image/jpeg"),
        }

        data = {
            "case_id": str(case_id),
            "detections_json": json.dumps(detections, ensure_ascii=False),
            "status": status,
            "summary_message": summary_message,
            "max_confidence": str(max_confidence),
        }

        response = requests.post(WEB_API_URL, files=files, data=data, timeout=30)
        response.raise_for_status()
        return response.json()


def move_robot_to_target(payload):
    """
    ตรงนี้เป็น placeholder
    ตอนเริ่มต้นให้ถือว่าได้รับคำสั่งแล้วรอ 3 วินาที
    ภายหลังค่อยแทนด้วยโค้ด control จริง
    """
    print("robot moving with payload:", payload)
    time.sleep(3)


def capture_robot_image():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("robot camera เปิดไม่ได้")

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("อ่านภาพจาก robot camera ไม่ได้")

    return frame


def process_robot_case(payload):
    case_id = payload.get("case_id")
    if case_id is None:
        print("payload ไม่มี case_id")
        return

    move_robot_to_target(payload)

    frame = capture_robot_image()
    result = model(frame)[0]
    plotted = result.plot()

    detections = extract_detection_details(result)
    status = get_detection_status(detections)
    summary_message = build_summary_message(detections)

    ts = time.strftime("%Y%m%d_%H%M%S")
    raw_path = os.path.join(SAVE_DIR, f"robot_raw_{ts}.jpg")
    result_path = os.path.join(SAVE_DIR, f"robot_result_{ts}.jpg")

    cv2.imwrite(raw_path, frame)
    cv2.imwrite(result_path, plotted)

    web_response = send_robot_result_to_web(
        case_id=case_id,
        raw_path=raw_path,
        result_path=result_path,
        detections=detections,
        status=status,
        summary_message=summary_message
    )

    print("robot web response:", web_response)


def on_connect(client, userdata, flags, rc):
    print("MQTT connected:", rc)
    client.subscribe(MQTT_TOPIC)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
        print("MQTT receive:", payload)
        process_robot_case(payload)
    except Exception as e:
        print("on_message error:", e)


def main():
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()

def extract_best_bbox_payload_from_result(result):
    """
    รับ result = results[0] จาก Ultralytics
    คืน payload สำหรับส่ง MQTT ไปหุ่นยนต์
    """
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return {
            "found": False,
            "class_name": None,
            "confidence": 0,
            "bbox_xyxy": None,
            "bbox_center": None,
            "bbox_area": None
        }

    confs = boxes.conf.tolist()
    best_idx = confs.index(max(confs))

    xyxy = boxes.xyxy.tolist()[best_idx]
    cls_id = int(boxes.cls.tolist()[best_idx])
    conf = float(boxes.conf.tolist()[best_idx])
    class_name = result.names[cls_id]

    x1, y1, x2, y2 = xyxy
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    area = (x2 - x1) * (y2 - y1)

    return {
        "found": True,
        "class_name": class_name,
        "confidence": round(conf * 100, 2),
        "bbox_xyxy": [round(v, 2) for v in [x1, y1, x2, y2]],
        "bbox_center": [round(cx, 2), round(cy, 2)],
        "bbox_area": round(area, 2)
    }


if __name__ == "__main__":
    main()