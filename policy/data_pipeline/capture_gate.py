"""Per-episode Pika start checks in one fixed station frame. No ROS or robot control."""

from __future__ import annotations

import numpy as np

from se3_math import geodesic_angle_deg, quat_xyzw_to_rotmat, rotmat_to_rpy_deg

ROLES = ("left", "right", "head")
MAX_SKEW_S = 0.06
MAX_AGE_S = 0.15
TEACH_S = 1.0


def _features(sample):
    features = {}
    for key in ROLES:
        pose = sample["poses"][key]
        pos = np.asarray(pose["pos"], dtype=float) * 1000
        rot = quat_xyzw_to_rotmat(pose["quat_xyzw"])
        gap = (
            0.0 if key == "head" else float(sample["grippers"][key]["distance"]) * 1000
        )
        if pos.shape != (3,) or not np.isfinite(pos).all() or not np.isfinite(gap):
            raise ValueError("无效定位数据")
        features[key] = (pos, rot, gap)
    return features


def _errors(now, ref, limits):
    result = {}
    for role in ROLES:
        p, r, g = now[role]
        p0, r0, g0 = ref[role]
        delta = p - p0
        angle = geodesic_angle_deg(r0, r)
        level = "ok"
        if role == "head":
            distance = np.linalg.norm(delta)
            for severity in ("stop", "warn"):
                if (
                    distance > limits[f"head_{severity}_mm"] + 1e-9
                    or angle > limits[f"head_{severity}_deg"] + 1e-9
                ):
                    level = severity
                    break
        elif (
            np.max(abs(delta)) > limits["hand_mm"] + 1e-9
            or angle > limits["hand_deg"] + 1e-9
            or abs(g - g0) > limits["opening_mm"] + 1e-9
        ):
            level = "stop"
        result[role] = {
            "level": level,
            "xyz": delta.tolist(),
            "rpy": rotmat_to_rpy_deg(r0.T @ r),
            "angle": angle,
            "gap": g - g0,
        }
    return result


class PoseGate:
    """With no reference, teach one static pose. A trigger never expires."""

    def __init__(self, limits: dict, reference: dict | None = None):
        self.limits = limits
        self.reference = reference
        self.target = _features(reference) if reference is not None else None
        self.duration = TEACH_S if reference is None else limits["hold_s"]
        self.cancel()

    def _reset(self):
        self.start = None
        self.last_time = None
        self.stamps = None
        self.samples = []

    def trigger(self):
        self._reset()
        self.waiting = True

    def cancel(self):
        self._reset()
        self.waiting = False

    def observe(self, packet, images=None):
        status = {
            "ready": False,
            "elapsed": 0.0,
            "duration": self.duration,
            "errors": {},
        }
        now = packet["mono_s"]
        sample = {"poses": packet["poses"], "grippers": packet["grippers"]}
        try:
            features = _features(sample)
            stamps = np.array(
                [sample["poses"][k]["stamp"] for k in ROLES]
                + [sample["grippers"][k]["stamp"] for k in ("left", "right")]
                + packet.get("image_stamps", [])
            )
            age = packet["ts_s"] - stamps
            frames = {sample["poses"][k]["frame_id"] for k in ROLES}
            if self.reference is not None:
                frames.add(self.reference["poses"]["left"]["frame_id"])
            if (
                len(frames) != 1
                or not np.isfinite(age).all()
                or np.max(abs(age)) > MAX_AGE_S
                or np.ptp(stamps) > MAX_SKEW_S
            ):
                raise ValueError("不同步")
        except (KeyError, ValueError, TypeError):
            self._reset()
            return dict(status, reason="等待三路定位与两路开度同步")

        if self.stamps is not None and np.any(stamps <= self.stamps):
            self._reset()
            return dict(status, reason="等待新的定位与开度数据")
        if self.last_time is not None and now - self.last_time > MAX_AGE_S:
            self._reset()
        if (
            self.samples
            and self.samples[0][0]["poses"]["left"]["frame_id"] not in frames
        ):
            self._reset()
        if not self.waiting:
            return status
        if self.target is not None:
            status["errors"] = _errors(features, self.target, self.limits)
            if any(row["level"] == "stop" for row in status["errors"].values()):
                self._reset()
                return status
        else:
            # Teaching has no target yet. Opposite excursions can each be close to
            # the first frame while the full range is too large for one pose.
            for _, _, prior in self.samples:
                errors = _errors(features, prior, self.limits)
                if any(row["level"] != "ok" for row in errors.values()):
                    self._reset()
                    status["reason"] = "姿势仍在变化，请保持静止"
                    break
        if self.start is None:
            self.start = now
        self.last_time, self.stamps = now, stamps
        if self.target is None:
            self.samples.append((sample, images, features))
        status["elapsed"] = now - self.start
        status["ready"] = status["elapsed"] + 1e-9 >= self.duration
        return status

    def representative(self):
        # Select one observation for all sensors. Averaging Euler angles or images
        # independently would invent a pose that never occurred.
        def vector(features):
            parts = []
            for key, (p, r, gap) in features.items():
                prefix = "head_warn" if key == "head" else "hand"
                parts.extend(
                    (
                        p / self.limits[prefix + "_mm"],
                        r.ravel() / np.radians(self.limits[prefix + "_deg"]),
                        [gap / self.limits["opening_mm"]],
                    )
                )
            return np.concatenate(parts)

        vectors = np.stack([vector(f) for _, _, f in self.samples])
        best = np.argmin(np.linalg.norm(vectors - np.median(vectors, axis=0), axis=1))
        return self.samples[best][:2]
