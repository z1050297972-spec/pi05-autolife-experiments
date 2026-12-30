"""保存策略实际收到的 batch 和反归一化前后的动作，只在工作站写入。"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from inference.shared.frame_header import CAMERA_NAMES
from inference.shared.log_writer import SESSION_NAME, LogWriter
from inference.shared.request_codec import InferRequest


class ModelLogger:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.writer = LogWriter("policy-io", 4)

    def record(
        self, req: InferRequest, batch: dict, rtc: dict, actions: Any, chunk: np.ndarray | None,
        *, failed_stage: str | None = None,
    ) -> None:
        if req.request_id == "warmup-0" and req.frame_seq == 0:
            return
        # 网络传入的 ID 不能直接用作路径。仅接受客户端生成的单层目录名。
        session = req.request_id.removesuffix(f"-{req.frame_seq:06d}")
        if not SESSION_NAME.fullmatch(session):
            session = f"unmatched_{uuid.uuid4().hex}"
        arrays = {
            "request_id": req.request_id, "frame_seq": req.frame_seq, "client_ts_ns": req.client_ts_ns,
            "input.state": req.state, "input.task": req.task, "image_encoding": req.image_encoding,
            **{f"pre.{name}": value for name, value in batch.items() if value is not None},
            **{f"rtc.{name}": value for name, value in rtc.items()},
        }
        if actions is not None:
            arrays["policy_output"] = actions
        if failed_stage:
            arrays["failed_stage"] = failed_stage
        elif chunk is not None:
            arrays["chunk"] = chunk
        if not self.writer.submit(self._save, session, arrays, req.images):
            logging.getLogger(__name__).warning("Model log queue full, skipped %s", req.request_id)

    def _save(self, session: str, arrays: dict, images: dict) -> None:
        import cv2
        import torch

        folder = self.root / session / "model"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        stem = f"step_{arrays['frame_seq']:06d}"
        target = folder / f"{stem}.npz"
        if target.exists():
            raise FileExistsError(target)
        for name in CAMERA_NAMES:
            path = folder / f"{stem}_{name}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(images[name], cv2.COLOR_RGB2BGR)):
                raise OSError(f"Cannot save {path}")
        for key, value in arrays.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu()
                if value.dtype == torch.bfloat16:
                    value = value.float()
                value = value.numpy()
            elif isinstance(value, dict):
                value = json.dumps(value, ensure_ascii=False, allow_nan=False)
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError(f"Unsupported model log value {key!r}")
            arrays[key] = array
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as fh:
            np.savez(fh, **arrays)
        tmp.replace(target)

    def close(self) -> None:
        self.writer.close()
