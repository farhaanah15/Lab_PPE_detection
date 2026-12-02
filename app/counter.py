"""
PPE counting logic (no ultralytics / DB dependency, so it is easy to unit test).

Input per frame:
  persons:    {track_id: [x1, y1, x2, y2]}
  detections: [(class_name, conf, [x1, y1, x2, y2]), ...]   from the PPE model

Per person and per PPE item we keep a short history of evidence:
  +1 = positive class seen (e.g. "Lab Coat"), -1 = negative class seen ("No Lab coat"), 0 = nothing.
Smoothed status over the window:
  wearing | missing | unknown   (items without a negative class can infer "missing" from absence)
Person state: pending (warm-up) | ok | unverified (nothing missing but some unknown) | missing
"""
from __future__ import annotations

from collections import deque

from .config import settings


def norm(s: str) -> str:
    return " ".join(str(s).lower().split())


class PPECounter:
    def __init__(self, fps: float):
        s = settings
        self.fps = fps
        self.items = s.items
        self.behaviors = s.behaviors
        self.required = [i for i in s.required if i in self.items]

        self.cls_map: dict[str, tuple[str, str, int]] = {}
        for item, c in self.items.items():
            for n in c["positive"]:
                self.cls_map[norm(n)] = ("item", item, 1)
            for n in c.get("negative", []):
                self.cls_map[norm(n)] = ("item", item, -1)
        for b, c in self.behaviors.items():
            for n in c["classes"]:
                self.cls_map[norm(n)] = ("behavior", b, 1)

        self.window = max(3, round(s.window_seconds * fps))
        self.warmup_frames = max(2, round(s.warmup_seconds * fps))
        self.lost_frames = max(1, round(s.lost_seconds * fps))
        self.min_track_frames = max(1, round(s.min_track_seconds * fps))
        self.violation_frames = max(1, round(s.violation_seconds * fps))
        self.behavior_min = max(2, round(s.behavior_min_seconds * fps))

        self.history: dict[int, dict] = {}
        self.registry: dict[int, dict] = {}
        self.last_seen: dict[int, int] = {}
        self.vio_since: dict[tuple, int] = {}
        self.vio_fired: set[tuple] = set()
        self.finished_count = 0
        self._finished_buffer: list[dict] = []

    # -------------------------------------------------------------- helpers
    def required_class_names(self) -> set[str]:
        return set(self.cls_map.keys())

    def _hist(self, pid):
        h = self.history.get(pid)
        if h is None:
            h = {"items": {i: deque(maxlen=self.window) for i in self.items},
                 "beh": {b: deque(maxlen=self.window) for b in self.behaviors}}
            self.history[pid] = h
        return h

    @staticmethod
    def _owner(box, persons, zone):
        """Assign a detection to the single best person (center inside box + vertical zone)."""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_d = None, 1e9
        for pid, (x1, y1, x2, y2) in persons.items():
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0 or not (x1 <= cx <= x2):
                continue
            rel = (cy - y1) / h
            if not (zone[0] <= rel <= zone[1]):
                continue
            d = abs(cx - (x1 + x2) / 2) / w
            if d < best_d:
                best, best_d = pid, d
        return best

    def _item_status(self, hist, item):
        pos, neg = hist.count(1), hist.count(-1)
        if pos == 0 and neg == 0:
            return "missing" if self.items[item].get("infer_missing") else "unknown"
        if pos > neg:
            return "wearing"
        if neg > pos:
            return "missing"
        return "unknown"

    # ------------------------------------------------------------ per frame
    def update(self, frame_idx: int, persons: dict, detections: list):
        evidence = {pid: {} for pid in persons}
        beh_ev = {pid: set() for pid in persons}
        for name, conf, box in detections:
            m = self.cls_map.get(norm(name))
            if not m:
                continue
            kind, key, pol = m
            zone = self.items[key]["zone"] if kind == "item" else self.behaviors[key]["zone"]
            pid = self._owner(box, persons, zone)
            if pid is None:
                continue
            if kind == "item":
                cur = evidence[pid].get(key)
                if cur is None or conf > cur[0]:
                    evidence[pid][key] = (conf, pol)
            else:
                beh_ev[pid].add(key)

        for pid in persons:
            reg = self.registry.setdefault(pid, {
                "first_frame": frame_idx, "frames": 0, "frames_eval": 0, "frames_ok": 0,
                "raw": {i: {"wearing": 0, "missing": 0} for i in self.items},
                "beh_frames": {b: 0 for b in self.behaviors},
            })
            reg["frames"] += 1
            self.last_seen[pid] = frame_idx
            h = self._hist(pid)
            for item in self.items:
                ev = evidence[pid].get(item)
                pol = ev[1] if ev else 0
                h["items"][item].append(pol)
                if pol == 1:
                    reg["raw"][item]["wearing"] += 1
                elif pol == -1:
                    reg["raw"][item]["missing"] += 1
            for b in self.behaviors:
                present = b in beh_ev[pid]
                h["beh"][b].append(present)
                if present:
                    reg["beh_frames"][b] += 1

        self._cleanup(frame_idx)
        snap, active = self._snapshot(persons)
        events = self._violations(frame_idx, active)
        for e in events:
            e["box"] = persons[e["track_id"]]
        return snap, events

    # -------------------------------------------------------------- snapshot
    def _snapshot(self, persons):
        counts = {i: {"wearing": 0, "missing": 0, "unknown": 0} for i in self.items}
        beh_counts = {b: 0 for b in self.behaviors}
        people, active = [], {}
        evaluated = pending = ok = unverified = with_viol = 0

        for pid, box in persons.items():
            reg = self.registry[pid]
            if reg["frames"] < self.warmup_frames:
                pending += 1
                people.append({"track_id": pid, "state": "pending", "items": {}, "missing": [],
                               "behaviors": [], "box": [round(v, 1) for v in box]})
                continue
            h = self.history[pid]
            st = {i: self._item_status(h["items"][i], i) for i in self.items}
            missing = [i for i in self.required if st[i] == "missing"]
            unknown_req = any(st[i] == "unknown" for i in self.required)
            state = "missing" if missing else ("unverified" if unknown_req else "ok")
            behs = [b for b in self.behaviors if sum(h["beh"][b]) >= self.behavior_min]

            evaluated += 1
            reg["frames_eval"] += 1
            if state == "ok":
                reg["frames_ok"] += 1
                ok += 1
            elif state == "unverified":
                unverified += 1
            else:
                with_viol += 1
            for i, v in st.items():
                counts[i][v] += 1
            for b in behs:
                beh_counts[b] += 1
            active[pid] = {"missing": missing, "behaviors": behs}
            people.append({"track_id": pid, "state": state, "items": st, "missing": missing,
                           "behaviors": behs, "box": [round(v, 1) for v in box]})

        snap = {
            "people_in_frame": len(persons),
            "evaluated": evaluated,
            "pending": pending,
            "fully_compliant": ok,
            "unverified": unverified,
            "with_violations": with_viol,
            "compliance_pct": round(100 * ok / evaluated, 1) if evaluated else None,
            "counts": counts,
            "behaviors": beh_counts,
            "unique_total": self.unique_count(),
            "people": people,
        }
        return snap, active

    # ------------------------------------------------------------ violations
    def _violations(self, frame_idx, active):
        keys = {}
        for pid, a in active.items():
            if a["missing"]:
                keys[(pid, "missing_ppe")] = a["missing"]
            for b in a["behaviors"]:
                keys[(pid, b)] = []
        events = []
        for key, missing in keys.items():
            start = self.vio_since.setdefault(key, frame_idx)
            if key not in self.vio_fired and frame_idx - start + 1 >= self.violation_frames:
                self.vio_fired.add(key)
                events.append({"track_id": key[0], "violation_type": key[1], "missing": list(missing),
                               "time_s": round(frame_idx / self.fps, 2)})
        for key in list(self.vio_since):
            if key in keys:
                continue
            pid = key[0]
            if pid in active or pid not in self.registry:  # evaluated & fine now, or track is gone
                self.vio_since.pop(key, None)
                self.vio_fired.discard(key)
        return events

    # --------------------------------------------------------------- unique
    def unique_count(self):
        active = sum(1 for r in self.registry.values() if r["frames"] >= self.min_track_frames)
        return self.finished_count + active

    def _finalize(self, pid):
        reg = self.registry.pop(pid, None)
        last = self.last_seen.pop(pid, None)
        self.history.pop(pid, None)
        for key in [k for k in self.vio_since if k[0] == pid]:
            self.vio_since.pop(key, None)
            self.vio_fired.discard(key)
        if reg is None or reg["frames"] < self.min_track_frames:
            return
        n = reg["frames"]
        self.finished_count += 1
        self._finished_buffer.append({
            "track_id": pid,
            "first_seen_s": round(reg["first_frame"] / self.fps, 2),
            "last_seen_s": round((last or reg["first_frame"]) / self.fps, 2),
            "visible_frames": n,
            "frames_eval": reg["frames_eval"],
            "compliant_pct": round(100 * reg["frames_ok"] / reg["frames_eval"], 1) if reg["frames_eval"] else None,
            "ppe_stats": {i: {"wearing_pct": round(100 * v["wearing"] / n, 1),
                              "missing_pct": round(100 * v["missing"] / n, 1)} for i, v in reg["raw"].items()},
            "behaviors": {b: f for b, f in reg["beh_frames"].items() if f},
        })

    def _cleanup(self, frame_idx):
        for pid in [p for p, f in self.last_seen.items() if frame_idx - f > self.lost_frames]:
            self._finalize(pid)

    def finalize_all(self):
        for pid in list(self.last_seen):
            self._finalize(pid)

    def drain_finished(self) -> list[dict]:
        out, self._finished_buffer = self._finished_buffer, []
        return out
