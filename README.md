# AI on Jetson Deployment

## Structure

- jetson_main → CCTV detect + send MQTT + send Web
- jetson_robot → receive MQTT + detect + send Web
- local_monitor → live camera monitor (Flask)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
