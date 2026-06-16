"""
test_api.py
End-to-end test suite for the Infant Pain Detection API.

Run from the backend/ folder AFTER the server is up:
    python test_api.py

The script:
  1. Registers an infant (POST /infant)
  2. Predicts pain from a synthetic test image (POST /predict)
  3. Generates a Grad-CAM heatmap (POST /heatmap)
  4. Fetches prediction history (GET /history/{infant_id})
  5. Fetches alerts (GET /alerts)
  6. Fetches latest status (GET /status/{infant_id})
  7. Verifies rows exist in MySQL directly via SQLAlchemy
"""

import io
import sys
import traceback
from datetime import datetime

import numpy as np
import requests
import cv2

BASE_URL = "http://localhost:8000"
INFANT_ID = "TEST_B001"
INFANT_NAME = "Test Baby"

# ─── Helpers ──────────────────────────────────────────────────────────────────

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"

passed = 0
failed = 0


def ok(msg: str):
    global passed
    passed += 1
    print(f"  {GREEN}✓ PASS{RESET}  {msg}")


def fail(msg: str, detail: str = ""):
    global failed
    failed += 1
    print(f"  {RED}✗ FAIL{RESET}  {msg}")
    if detail:
        print(f"         {RED}{detail}{RESET}")


def section(title: str):
    print(f"\n{CYAN}{'─'*55}{RESET}")
    print(f"{CYAN}  {title}{RESET}")
    print(f"{CYAN}{'─'*55}{RESET}")


def make_test_image_bytes(width=320, height=240) -> bytes:
    """Create a synthetic BGR image with a skin-coloured oval (fake face)."""
    img = np.full((height, width, 3), (30, 30, 30), dtype=np.uint8)
    cx, cy = width // 2, height // 2
    # skin-tone ellipse
    cv2.ellipse(img, (cx, cy), (80, 100), 0, 0, 360, (100, 150, 220), -1)
    # eyes
    cv2.circle(img, (cx - 30, cy - 20), 10, (30, 30, 30), -1)
    cv2.circle(img, (cx + 30, cy - 20), 10, (30, 30, 30), -1)
    # mouth
    cv2.ellipse(img, (cx, cy + 30), (25, 12), 0, 0, 180, (80, 60, 120), 2)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


# ─── Test 1: Root health check ────────────────────────────────────────────────

section("TEST 1 – Health Check  GET /")
try:
    r = requests.get(f"{BASE_URL}/", timeout=10)
    if r.status_code == 200 and "running" in r.json().get("message", "").lower():
        ok(f"Root endpoint reachable  →  {r.json()['message']}")
    else:
        fail("Root endpoint", f"Status {r.status_code}  Body: {r.text[:200]}")
except Exception as e:
    fail("Root endpoint", str(e))
    print(f"\n{RED}Server not reachable. Make sure uvicorn is running on port 8000.{RESET}")
    sys.exit(1)


# ─── Test 2: Register infant ──────────────────────────────────────────────────

section("TEST 2 – Register Infant  POST /infant")
try:
    payload = {"infant_id": INFANT_ID, "name": INFANT_NAME, "age_days": 5}
    r = requests.post(f"{BASE_URL}/infant", json=payload, timeout=10)
    if r.status_code in (200, 201):
        data = r.json()
        ok(f"Infant registered  →  id={data['infant_id']}  name={data['name']}")
    elif r.status_code == 409:
        ok(f"Infant already exists (idempotent)  →  {r.json().get('detail','')}")
    else:
        fail("Register infant", f"Status {r.status_code}  Body: {r.text[:300]}")
except Exception as e:
    fail("Register infant", traceback.format_exc())


# ─── Test 3: Duplicate infant (expects 409) ───────────────────────────────────

section("TEST 3 – Duplicate Infant (expect 409)")
try:
    payload = {"infant_id": INFANT_ID, "name": "Duplicate", "age_days": 1}
    r = requests.post(f"{BASE_URL}/infant", json=payload, timeout=10)
    if r.status_code == 409:
        ok("Duplicate correctly rejected with 409 Conflict")
    else:
        fail("Duplicate infant", f"Expected 409 got {r.status_code}")
except Exception as e:
    fail("Duplicate infant", str(e))


# ─── Test 4: Predict pain ─────────────────────────────────────────────────────

section("TEST 4 – Pain Prediction  POST /predict")
prediction_data = {}
try:
    img_bytes = make_test_image_bytes()
    files = {"file": ("test_infant.jpg", img_bytes, "image/jpeg")}
    data  = {"infant_id": INFANT_ID}
    r = requests.post(f"{BASE_URL}/predict", files=files, data=data, timeout=60)
    if r.status_code == 200:
        prediction_data = r.json()
        ok(f"Prediction received  →  pain_level='{prediction_data['pain_level']}'")
        ok(f"pain_score={prediction_data['pain_score']}  confidence={prediction_data['confidence']}")
        ok(f"image_path={prediction_data['image_path']}")
        ok(f"alert_created={prediction_data['alert_created']}")
        ok(f"timestamp={prediction_data['timestamp']}")
    else:
        fail("Prediction", f"Status {r.status_code}  Body: {r.text[:400]}")
except Exception as e:
    fail("Prediction", traceback.format_exc())


# ─── Test 5: Heatmap ──────────────────────────────────────────────────────────

section("TEST 5 – Grad-CAM Heatmap  POST /heatmap")
try:
    img_bytes = make_test_image_bytes()
    files = {"file": ("test_infant.jpg", img_bytes, "image/jpeg")}
    data  = {"infant_id": INFANT_ID}
    r = requests.post(f"{BASE_URL}/heatmap", files=files, data=data, timeout=60)
    if r.status_code == 200:
        hm = r.json()
        ok(f"Heatmap generated  →  url={hm['heatmap_image_url']}")
        ok(f"pain_level='{hm['pain_level']}'  pain_score={hm['pain_score']}")
    else:
        fail("Heatmap", f"Status {r.status_code}  Body: {r.text[:400]}")
except Exception as e:
    fail("Heatmap", traceback.format_exc())


# ─── Test 6: History ──────────────────────────────────────────────────────────

section(f"TEST 6 – Pain History  GET /history/{INFANT_ID}")
try:
    r = requests.get(f"{BASE_URL}/history/{INFANT_ID}", timeout=10)
    if r.status_code == 200:
        hist = r.json()
        ok(f"History retrieved  →  total_records={hist['total_records']}")
        for item in hist["history"]:
            print(f"         {YELLOW}→{RESET} [{item['timestamp']}]  {item['pain_level']}  "
                  f"score={item['pain_score']}  conf={item['confidence']}")
    else:
        fail("History", f"Status {r.status_code}  Body: {r.text[:300]}")
except Exception as e:
    fail("History", str(e))


# ─── Test 7: Alerts ───────────────────────────────────────────────────────────

section("TEST 7 – Alerts  GET /alerts")
try:
    r = requests.get(f"{BASE_URL}/alerts", timeout=10)
    if r.status_code == 200:
        alerts = r.json()
        ok(f"Alerts endpoint OK  →  {len(alerts)} alert(s) found")
        for a in alerts:
            print(f"         {YELLOW}⚠{RESET}  id={a['id']}  infant={a['infant_id']}  "
                  f"level={a['pain_level']}  conf={a['confidence']}  status={a['alert_status']}")
    else:
        fail("Alerts", f"Status {r.status_code}  Body: {r.text[:300]}")
except Exception as e:
    fail("Alerts", str(e))


# ─── Test 8: Status ───────────────────────────────────────────────────────────

section(f"TEST 8 – Latest Status  GET /status/{INFANT_ID}")
try:
    r = requests.get(f"{BASE_URL}/status/{INFANT_ID}", timeout=10)
    if r.status_code == 200:
        st = r.json()
        ok(f"Status retrieved  →  pain_level='{st['pain_level']}'  "
           f"score={st['pain_score']}  alert_active={st['alert_active']}")
    else:
        fail("Status", f"Status {r.status_code}  Body: {r.text[:300]}")
except Exception as e:
    fail("Status", str(e))


# ─── Test 9: Invalid infant (404) ────────────────────────────────────────────

section("TEST 9 – Unknown Infant (expect 404)")
try:
    r = requests.get(f"{BASE_URL}/status/GHOST_999", timeout=10)
    if r.status_code == 404:
        ok("Unknown infant correctly returns 404 Not Found")
    else:
        fail("Unknown infant", f"Expected 404 got {r.status_code}: {r.text[:200]}")
except Exception as e:
    fail("Unknown infant", str(e))


# ─── Test 10: MySQL direct check ─────────────────────────────────────────────

section("TEST 10 – MySQL Direct Verification")
try:
    from sqlalchemy import create_engine, text
    engine = create_engine(
        "mysql+pymysql://root:rehan15@localhost:3306/infant_pain?charset=utf8mb4",
        pool_pre_ping=True,
    )
    with engine.connect() as conn:
        infants_count = conn.execute(
            text("SELECT COUNT(*) FROM infants WHERE infant_id = :id"),
            {"id": INFANT_ID}
        ).scalar()
        preds_count = conn.execute(
            text("SELECT COUNT(*) FROM pain_predictions WHERE infant_id = :id"),
            {"id": INFANT_ID}
        ).scalar()
        alerts_count = conn.execute(
            text("SELECT COUNT(*) FROM alerts")
        ).scalar()

    if infants_count and infants_count > 0:
        ok(f"MySQL  infants table       → {infants_count} row(s) for {INFANT_ID}")
    else:
        fail("MySQL infants", f"No row found for {INFANT_ID}")

    if preds_count and preds_count > 0:
        ok(f"MySQL  pain_predictions    → {preds_count} row(s) stored")
    else:
        fail("MySQL pain_predictions", "No prediction rows found")

    ok(f"MySQL  alerts table        → {alerts_count} total alert(s)")

except Exception as e:
    fail("MySQL direct check", traceback.format_exc())


# ─── Summary ─────────────────────────────────────────────────────────────────

print(f"\n{'='*55}")
total = passed + failed
print(f"  Results:  {GREEN}{passed} passed{RESET}  |  {RED}{failed} failed{RESET}  |  {total} total")
print(f"{'='*55}\n")
if failed == 0:
    print(f"{GREEN}  🎉 All tests passed! Data is flowing into MySQL.{RESET}\n")
else:
    print(f"{YELLOW}  ⚠  Some tests failed. Check the server logs in backend/logs/{RESET}\n")
