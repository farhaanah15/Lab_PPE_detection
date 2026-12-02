"""Draw boxes + summary panel on a frame."""
import cv2

COLORS = {
    "pending": (160, 160, 160),
    "ok": (0, 200, 0),
    "unverified": (0, 190, 255),
    "missing": (0, 0, 255),
}


def draw(frame, snap):
    for p in snap["people"]:
        x1, y1, x2, y2 = map(int, p["box"])
        color = COLORS.get(p["state"], (255, 255, 255))
        if p["state"] == "pending":
            label = f"#{p['track_id']} ..."
        elif p["state"] == "missing":
            label = f"#{p['track_id']} missing: " + ",".join(p["missing"])
        elif p["state"] == "unverified":
            label = f"#{p['track_id']} unverified"
        else:
            label = f"#{p['track_id']} OK"
        if p["behaviors"]:
            label += " | " + ",".join(p["behaviors"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    lines = [f"In frame: {snap['people_in_frame']}  Compliant: {snap['fully_compliant']}  "
             f"Unique: {snap['unique_total']}"]
    lines += [f"{i}: {c['wearing']} wearing / {c['missing']} missing" for i, c in snap["counts"].items()]
    for i, t in enumerate(lines):
        y = 22 + 22 * i
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
        cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    return frame
