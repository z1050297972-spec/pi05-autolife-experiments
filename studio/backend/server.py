"""aiohttp HTTP + SSE backend for π0.5 AutoLife Studio."""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
from pathlib import Path
from typing import Any

from aiohttp import web

from .job_runner import STUDIO_INFER_TOKEN, JobManager, JobValidationError
from .repo_scanner import (
    get_dataset_20d_stats,
    get_gpu_telemetry,
    get_overview_payload,
    safe_resolve_artifact,
)

STUDIO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = STUDIO_ROOT / "frontend" / "dist"


@web.middleware
async def cors_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
    if request.method == "OPTIONS":
        resp: web.StreamResponse = web.Response(status=204)
    else:
        resp = await handler(request)
    origin = request.headers.get("Origin", "")
    # Allow local Vite dev server and Tauri webview origins only
    if (
        origin.startswith("http://127.0.0.1:")
        or origin.startswith("http://localhost:")
        or origin.startswith("tauri://")
        or origin == "http://tauri.localhost"
        or origin == "https://tauri.localhost"
    ):
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


def create_app() -> web.Application:
    app = web.Application(middlewares=[cors_middleware])
    manager = JobManager()
    app["jobs"] = manager

    async def handle_health(_: web.Request) -> web.Response:
        return web.json_response({"ok": True, "service": "pi05-autolife-studio"})

    async def handle_overview(_: web.Request) -> web.Response:
        active_port = manager.active_inference_port()
        payload = await asyncio.to_thread(
            get_overview_payload, active_port, STUDIO_INFER_TOKEN
        )
        payload["jobs"] = manager.list_jobs()
        return web.json_response(payload)

    async def handle_gpus(_: web.Request) -> web.Response:
        gpus = await asyncio.to_thread(get_gpu_telemetry)
        return web.json_response({"gpus": gpus})

    async def handle_dataset_stats(request: web.Request) -> web.Response:
        ds_path = request.query.get("path", "").strip()
        stats = await asyncio.to_thread(get_dataset_20d_stats, ds_path)
        if stats is None:
            return web.json_response({"error": "未找到该数据集的 20D 统计量文件"}, status=404)
        return web.json_response({"stats": stats})

    async def handle_artifact(request: web.Request) -> web.StreamResponse:
        rel = request.query.get("path", "")
        resolved = safe_resolve_artifact(rel)
        if not resolved:
            raise web.HTTPNotFound(text="Artifact not found or not allowed")
        ctype, _ = mimetypes.guess_type(str(resolved))
        return web.FileResponse(
            path=resolved,
            headers={"Content-Type": ctype or "application/octet-stream"},
        )

    async def handle_list_jobs(_: web.Request) -> web.Response:
        return web.json_response({"jobs": manager.list_jobs()})

    async def handle_get_job(request: web.Request) -> web.Response:
        jid = request.match_info["job_id"]
        rec = manager.get_job(jid)
        if not rec:
            raise web.HTTPNotFound(text="Job not found")
        return web.json_response({"job": rec.to_summary(include_lines=True)})

    async def handle_start_job(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须为合法 JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "请求体必须为 JSON 对象"}, status=400)
        action = str(body.get("action", "")).strip()
        params = body.get("params") or {}
        confirmed = bool(body.get("confirmed", False))
        if not isinstance(params, dict):
            return web.json_response({"error": "params 必须为对象"}, status=400)
        try:
            rec = await manager.start_job(action, params, confirmed=confirmed)
        except JobValidationError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"job": rec.to_summary(include_lines=True)}, status=201)

    async def handle_cancel_job(request: web.Request) -> web.Response:
        jid = request.match_info["job_id"]
        ok = await manager.cancel_job(jid)
        return web.json_response({"cancelled": ok})

    async def handle_delete_job(request: web.Request) -> web.Response:
        jid = request.match_info["job_id"]
        ok = manager.delete_job(jid)
        return web.json_response({"deleted": ok})

    async def handle_clear_jobs(_: web.Request) -> web.Response:
        removed = manager.clear_finished()
        return web.json_response({"removed": removed})

    async def handle_stream_job(request: web.Request) -> web.StreamResponse:
        jid = request.match_info["job_id"]
        rec = manager.get_job(jid)
        if not rec:
            raise web.HTTPNotFound(text="Job not found")

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)

        # Subscribe BEFORE snapshotting lines, and wrap entire lifecycle in try/finally to prevent queue leaks
        q = manager.subscribe(jid) if rec.status == "running" else None
        try:
            snapshot = rec.to_summary(include_lines=True)
            init_payload = json.dumps(
                {"type": "init", "job": snapshot},
                ensure_ascii=False,
            )
            await resp.write(f"data: {init_payload}\n\n".encode("utf-8"))

            if q is None:
                done_payload = json.dumps(
                    {"type": "done", "job": rec.to_summary(include_lines=False)},
                    ensure_ascii=False,
                )
                await resp.write(f"data: {done_payload}\n\n".encode("utf-8"))
                await resp.write_eof()
                return resp

            while True:
                if q.empty() and rec.status != "running":
                    done_payload = json.dumps(
                        {"type": "done", "job": rec.to_summary(include_lines=False)},
                        ensure_ascii=False,
                    )
                    await resp.write(f"data: {done_payload}\n\n".encode("utf-8"))
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    if rec.status != "running":
                        done_payload = json.dumps(
                            {"type": "done", "job": rec.to_summary(include_lines=False)},
                            ensure_ascii=False,
                        )
                        await resp.write(f"data: {done_payload}\n\n".encode("utf-8"))
                        break
                    await resp.write(b": keepalive\n\n")
                    continue
                payload = json.dumps(ev, ensure_ascii=False)
                await resp.write(f"data: {payload}\n\n".encode("utf-8"))
                if ev.get("type") == "done":
                    break
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            if q is not None:
                manager.unsubscribe(jid, q)
        return resp

    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/overview", handle_overview)
    app.router.add_get("/api/gpus", handle_gpus)
    app.router.add_get("/api/dataset-stats", handle_dataset_stats)
    app.router.add_get("/api/artifact", handle_artifact)
    app.router.add_get("/api/jobs", handle_list_jobs)
    app.router.add_post("/api/jobs", handle_start_job)
    app.router.add_post("/api/jobs/clear", handle_clear_jobs)
    app.router.add_get("/api/jobs/{job_id}", handle_get_job)
    app.router.add_delete("/api/jobs/{job_id}", handle_delete_job)
    app.router.add_post("/api/jobs/{job_id}/cancel", handle_cancel_job)
    app.router.add_get("/api/jobs/{job_id}/stream", handle_stream_job)

    # Serve built frontend assets when available (supports both direct web mode & Tauri fallback)
    if (FRONTEND_DIST / "assets").is_dir():
        app.router.add_static("/assets", FRONTEND_DIST / "assets")

    async def handle_spa(_: web.Request) -> web.StreamResponse:
        index_file = FRONTEND_DIST / "index.html"
        if index_file.is_file():
            return web.FileResponse(index_file)
        return web.Response(
            text="Frontend not built yet. Run: cd studio/frontend && npm run build",
            status=200,
            content_type="text/plain",
        )

    app.router.add_get("/", handle_spa)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="π0.5 AutoLife Studio aiohttp backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        web.run_app(create_app(), host=args.host, port=args.port, print=print)
    except OSError as exc:
        raise SystemExit(
            f"[studio] 端口 {args.host}:{args.port} 已被占用 ({exc})。"
            f"请先在原终端 Ctrl+C 重启，或指定 PI05_STUDIO_PORT=8766 bash studio/run_studio.sh"
        ) from None


if __name__ == "__main__":
    main()
