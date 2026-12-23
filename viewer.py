#!/usr/bin/env python3
"""
Object Library Viewer — browse the deduplicated object library.

Usage:
    pip install fastapi uvicorn jinja2
    python viewer.py
    # → open http://localhost:8888
"""

import json
import errno
import gzip
import html as html_lib
import os
import signal
import shutil
import subprocess
import sys
import threading
import traceback
import uuid
from collections import Counter, defaultdict
from functools import lru_cache
from functools import wraps
from contextvars import ContextVar
from edit_transactions import FileTransaction,read_json,read_record,difference,apply_difference,fingerprint,recover,expire_record,atomic_bytes
from urllib.parse import quote
from copy import deepcopy
from io import BytesIO
from datetime import datetime, timezone
from typing import Literal
from pathlib import Path

# Configure CUDA allocation before any lazily imported model module loads torch.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
OFFLINE_REVIEW = os.environ.get("ROBOCOIN_OFFLINE_REVIEW", "0").lower() in {
    "1", "true", "yes", "on",
}
if not OFFLINE_REVIEW:
    from dedup_tree import (
        backfill_layout_instance_fingerprints,
        generate_layout as generate_dedup_tree_layout,
        inherit_unchanged_adjustments,
        load_layout as load_dedup_tree_layout,
        move_instance as move_dedup_tree_instance,
        rebuild_library as rebuild_library_from_tree,
        save_layout as save_dedup_tree_layout,
        trash_instance as trash_dedup_tree_instance,
        TREE_PATH as DEDUP_TREE_PATH,
    )
else:
    DEDUP_TREE_PATH = Path("disabled-in-offline-review-mode")
from project_paths import portable_path, resolve_project_path
from object_path_ids import REGISTRY_NAME, instance_path_id, needs_code_upgrade, path_view
from semantic_prompts import PROMPT_STRATEGY
from noun_translations import prompt_zh

BASE_DIR = Path(__file__).resolve().parent
LIBRARY_INDEX = BASE_DIR / "objects" / "new_library" / "index.json"
LIBRARY_STATE = BASE_DIR / "objects" / "new_library" / "build_state.json"
LIBRARY_DIR = BASE_DIR / "objects" / "new_library"
CROPS_DIR = BASE_DIR / "objects" / "crops"
TRACKS_DIR = BASE_DIR / "objects" / "tracks"
WORK_DIR = BASE_DIR / "objects" / "new_library_work"
DEDUP_CANDIDATES = WORK_DIR / "dedup_candidates.json"
DEDUP_DECISIONS = WORK_DIR / "dedup_decisions.json"
DEDUP_UNDO_DIR = WORK_DIR / "dedup_tree_undo"
DEDUP_UNDO_LIMIT = 10
ATTRIBUTE_OVERRIDES = WORK_DIR / "attribute_overrides.json"
ATTRIBUTE_TAXONOMY = BASE_DIR / "ontology" / "attribute_taxonomies.json"
REVIEW_TEMPLATE = BASE_DIR / "templates" / "review.html"
DEDUP_TEMPLATE = BASE_DIR / "templates" / "dedup.html"
OBJECT_LINK_TEMPLATE = BASE_DIR / "templates" / "object_links.html"
OBJECT_LINK_MANIFEST = BASE_DIR / "objects" / "object_text_links" / "manifest.json"
OBJECT_LINK_DATASETS = BASE_DIR / "RoboCOIN_datasets"
OBJECT_LINK_PREVIEWS = BASE_DIR / "objects" / "object_text_links" / "previews"

# StaticFiles requires its target directories to exist even when the library is
# still empty (for example before the first successful Stage 1 run).
LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
CROPS_DIR.mkdir(parents=True, exist_ok=True)
TRACKS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI()


@app.exception_handler(OSError)
async def storage_error_response(request, exc):
    if exc.errno in (errno.ENOSPC,errno.EDQUOT):
        return JSONResponse(status_code=507,content={'detail':'磁盘空间不足，写入失败。请先释放空间，再重试；不要反复点击保存。'})
    traceback.print_exception(type(exc),exc,exc.__traceback__)
    return JSONResponse(status_code=500,content={'detail':'文件写入失败，请检查程序日志。'})

# Serve crop images and library (canonical) images
app.mount("/crops", StaticFiles(directory=str(CROPS_DIR)), name="crops")
app.mount("/library", StaticFiles(directory=str(LIBRARY_DIR)), name="library")
app.mount("/tracks", StaticFiles(directory=str(TRACKS_DIR)), name="tracks")

EDIT_LOCK = threading.Lock()
JOB_LOCK = threading.Lock()
DEDUP_LOCK = threading.RLock()
LIBRARY_BUILD_LOCK = threading.RLock()
LIBRARY_SYNC_LOCK = threading.Lock()
JOBS: dict[str, dict] = {}
LIBRARY_SYNC_MARKER = WORK_DIR / ".dedup_library_sync_pending"
LIBRARY_SYNC_STATE: dict = {
    "revision": 0,
    "completed_revision": 0,
    "running": False,
    "error": None,
    "layout": None,
    "thread": None,
}
PROGRESS_PREFIX = "@@PROGRESS "
_EDIT_TRANSACTION=ContextVar('review_edit_transaction',default=None)
_save_tree_unwrapped=save_dedup_tree_layout if not OFFLINE_REVIEW else None


def save_dedup_tree_layout(layout,archive_existing=False):
    tx=_EDIT_TRANSACTION.get()
    if tx is not None:return tx.write_json(DEDUP_TREE_PATH,layout)
    return _save_tree_unwrapped(layout,archive_existing=archive_existing)


def atomic_tree_edit(fn):
    @wraps(fn)
    def wrapped(*args,**kwargs):
        with DEDUP_LOCK:
            if _EDIT_TRANSACTION.get() is not None:return fn(*args,**kwargs)
            tx=FileTransaction(DEDUP_UNDO_DIR.parent/'.edit_transactions',DEDUP_UNDO_DIR,DEDUP_UNDO_LIMIT)
            token=_EDIT_TRANSACTION.set(tx)
            try:
                result=fn(*args,**kwargs)
                callbacks=bool(tx.callbacks)
                tx.commit()
                if tx.callback_errors:
                    with LIBRARY_SYNC_LOCK:LIBRARY_SYNC_STATE['error']=str(tx.callback_errors[0])
                if callbacks and isinstance(result,dict) and 'library_sync_revision' in result:
                    result['library_sync_revision']=LIBRARY_SYNC_STATE['revision']
                return result
            except BaseException:
                tx.rollback();raise
            finally:_EDIT_TRANSACTION.reset(token)
    return wrapped
SAM3_MODEL_LOCK = threading.RLock()
SAM3_DETECTOR = None
SAM3_PROCESSOR = None


@app.on_event("shutdown")
def _shutdown_models() -> None:
    _unload_resident_sam3()


def _job_return_code(job: dict) -> int | None:
    process = job.get("process")
    if process is not None:
        return process.poll()
    if job.get("thread") is not None and job["thread"].is_alive():
        return None
    return_code = job.get("return_code")
    return int(return_code) if return_code is not None else 1


def _job_is_running(job: dict) -> bool:
    return _job_return_code(job) is None


def _assert_no_model_job() -> None:
    """Prevent metadata/library mutations while a model subprocess owns them."""
    with JOB_LOCK:
        if any(_job_is_running(job) for job in JOBS.values()):
            raise HTTPException(status_code=409, detail="模型任务运行期间不能修改物体库或去重状态")


def _write_library_sync_marker(revision: int) -> None:
    """Persist pending state so a stopped viewer resumes the exact rebuild."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    temporary = LIBRARY_SYNC_MARKER.with_suffix(".tmp")
    temporary.write_text(str(revision))
    temporary.replace(LIBRARY_SYNC_MARKER)


def _rebuild_library_serialized(layout: dict,revision=None):
    """Snapshot only after acquiring the library writer lock, before edits resume."""
    from incremental_library import sync_tree
    import stage4_dedup as stage
    with DEDUP_LOCK:
        if revision is not None and revision!=LIBRARY_SYNC_STATE['revision']:return None
        LIBRARY_BUILD_LOCK.acquire()
        try:items=list(_dedup_tree_items().values())
        except BaseException:
            LIBRARY_BUILD_LOCK.release();raise
    try:
        return sync_tree(layout,items,LIBRARY_DIR,stage.ID_REGISTRY_PATH)
    finally:LIBRARY_BUILD_LOCK.release()


def _library_sync_worker() -> None:
    """Coalesce rapid tree edits while preserving the full rebuild algorithm."""
    while True:
        # A short debounce turns several consecutive drags into one full rebuild.
        threading.Event().wait(0.6)
        with LIBRARY_SYNC_LOCK:
            revision = int(LIBRARY_SYNC_STATE["revision"])
            layout = deepcopy(LIBRARY_SYNC_STATE["layout"])
            LIBRARY_SYNC_STATE["running"] = True
            LIBRARY_SYNC_STATE["error"] = None
        error = None
        try:
            _rebuild_library_serialized(layout,revision)
        except Exception as exc:  # keep the saved tree and expose retryable status
            error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        with DEDUP_LOCK, LIBRARY_SYNC_LOCK:
            if revision != LIBRARY_SYNC_STATE["revision"]:
                # A newer tree was saved while this rebuild was running.
                continue
            LIBRARY_SYNC_STATE["running"] = False
            LIBRARY_SYNC_STATE["error"] = error
            if error is None:
                LIBRARY_SYNC_STATE["completed_revision"] = revision
                LIBRARY_SYNC_MARKER.unlink(missing_ok=True)
            LIBRARY_SYNC_STATE["thread"] = None
            return


def _schedule_library_sync(layout: dict) -> int:
    """Save one latest-layout snapshot and ensure exactly one worker exists."""
    tx=_EDIT_TRANSACTION.get()
    if tx is not None and tx.state['status']!='committed':
        saved=deepcopy(layout)
        tx.write_json(LIBRARY_SYNC_MARKER,int(LIBRARY_SYNC_STATE['revision'])+1,undoable=False)
        tx.callbacks.append(lambda:_schedule_library_sync(saved))
        return int(LIBRARY_SYNC_STATE['revision'])+1
    with LIBRARY_SYNC_LOCK:
        revision = int(LIBRARY_SYNC_STATE["revision"]) + 1
        LIBRARY_SYNC_STATE.update({
            "revision": revision,
            "layout": deepcopy(layout),
            "error": None,
        })
        _write_library_sync_marker(revision)
        worker = LIBRARY_SYNC_STATE.get("thread")
        if worker is None or not worker.is_alive():
            worker = threading.Thread(
                target=_library_sync_worker,
                name="dedup-library-sync",
                daemon=True,
            )
            LIBRARY_SYNC_STATE["thread"] = worker
            worker.start()
        return revision


def _dedup_undo_snapshots() -> list[Path]:
    if not DEDUP_UNDO_DIR.is_dir():
        return []
    return sorted(DEDUP_UNDO_DIR.glob("*.json.gz"))


def _record_dedup_undo(layout: dict, action: str) -> None:
    """Persist the state before one human tree edit."""
    tx=_EDIT_TRANSACTION.get()
    if tx is not None:
        tx.action=action
        return
    DEDUP_UNDO_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = DEDUP_UNDO_DIR / f"{stamp}_{uuid.uuid4().hex[:8]}.json.gz"
    temporary = target.with_suffix(target.suffix + ".tmp")
    payload = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "layout": layout,
        "attribute_overrides": (
            json.loads(ATTRIBUTE_OVERRIDES.read_text())
            if ATTRIBUTE_OVERRIDES.is_file() else {}
        ),
    }
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as output:
            json.dump(payload, output, ensure_ascii=False)
        temporary.replace(target)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    for expired in _dedup_undo_snapshots()[:-DEDUP_UNDO_LIMIT]:
        expired.unlink(missing_ok=True)


def _dedup_undo_info() -> dict:
    tx=_EDIT_TRANSACTION.get()
    if tx is not None and tx.action:return {'can_undo':True,'undo_action':tx.action}
    snapshots = _dedup_undo_snapshots()
    if not snapshots:
        return {"can_undo": False, "undo_action": ""}
    try:
        with gzip.open(snapshots[-1], "rt", encoding="utf-8") as source:
            payload = json.load(source)
        action = str(payload.get("action", "上一步人工调整"))
    except (OSError, json.JSONDecodeError):
        action = "上一步人工调整"
    return {"can_undo": True, "undo_action": action}


def _load_latest_dedup_undo() -> tuple[Path, dict, str, dict | None]:
    snapshots = _dedup_undo_snapshots()
    if not snapshots:
        raise HTTPException(status_code=409, detail="当前没有可以撤销的人工调整")
    snapshot = snapshots[-1]
    try:
        with gzip.open(snapshot, "rt", encoding="utf-8") as source:
            payload = json.load(source)
        layout = payload["layout"]
        if not isinstance(layout, dict):
            raise ValueError("invalid layout")
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="撤销记录损坏，无法恢复") from exc
    stored_overrides = payload.get("attribute_overrides")
    if stored_overrides is not None and not isinstance(stored_overrides, dict):
        raise HTTPException(status_code=500, detail="撤销记录中的人工属性无效")
    return (
        snapshot,
        layout,
        str(payload.get("action", "上一步人工调整")),
        stored_overrides,
    )


@app.on_event("startup")
def _resume_pending_library_sync() -> None:
    recover(DEDUP_UNDO_DIR.parent/'.edit_transactions')
    recover(LIBRARY_DIR.parent/'.library_transactions')
    _migrate_differential_undo()
    if DEDUP_TREE_PATH.is_file():
        layout = load_dedup_tree_layout()
        registry = read_json(LIBRARY_DIR.parent / REGISTRY_NAME)
        needs_paths = LIBRARY_INDEX.is_file() and (registry is None or needs_code_upgrade(layout, registry))
        if LIBRARY_SYNC_MARKER.is_file() or needs_paths:
            _schedule_library_sync(layout)


def _migrate_differential_undo():
    if not DEDUP_TREE_PATH.is_file():return
    after_layout=read_json(DEDUP_TREE_PATH);after_overrides=read_json(ATTRIBUTE_OVERRIDES) or {}
    records=_dedup_undo_snapshots()
    for path in reversed(records[-DEDUP_UNDO_LIMIT:]):
        record=read_record(path)
        if record.get('version')==2:
            for c in reversed(record['changes']):
                if c['path']==str(DEDUP_TREE_PATH.resolve()):after_layout=apply_difference(after_layout,c['delta'],True)
                elif c['path']==str(ATTRIBUTE_OVERRIDES.resolve()):after_overrides=apply_difference(after_overrides,c['delta'],True)
            continue
        before_layout=record['layout'];before_overrides=record.get('attribute_overrides',{})
        changes=[]
        for target,before,after in [(DEDUP_TREE_PATH,before_layout,after_layout),(ATTRIBUTE_OVERRIDES,before_overrides,after_overrides)]:
            delta=difference(before,after)
            if delta:changes.append({'path':str(target.resolve()),'kind':'json','before':fingerprint(before),'after':fingerprint(after),'delta':delta})
        new={'version':2,'id':uuid.uuid4().hex,'action':record['action'],'changes':changes,'moves':[]}
        atomic_bytes(path,gzip.compress(json.dumps(new,ensure_ascii=False).encode(),compresslevel=1))
        after_layout=before_layout;after_overrides=before_overrides
    for path in records[:-DEDUP_UNDO_LIMIT]:expire_record(path)


def _append_job_log(job: dict, message: str) -> None:
    with job["log_path"].open("a") as log_file:
        log_file.write(message.rstrip() + "\n")
        log_file.flush()


def _resident_sam3(gpu: int = 0, require_interactivity: bool = False):
    """Lazily load and retain the SAM3 image model used by review refinement."""
    global SAM3_DETECTOR, SAM3_PROCESSOR
    if (
        require_interactivity
        and SAM3_DETECTOR is not None
        and SAM3_DETECTOR.inst_interactive_predictor is None
    ):
        _unload_resident_sam3()
    if SAM3_DETECTOR is None or SAM3_PROCESSOR is None:
        from stage1_track_select import DEFAULT_CKPT, load_sam3_detector

        checkpoint = Path(os.environ.get("SAM3_CKPT", str(DEFAULT_CKPT)))
        SAM3_DETECTOR, SAM3_PROCESSOR = load_sam3_detector(
            checkpoint,
            gpu,
            enable_inst_interactivity=require_interactivity,
        )
    return SAM3_DETECTOR, SAM3_PROCESSOR


def _unload_resident_sam3() -> bool:
    """Release the review model before another GPU-heavy pipeline starts."""
    global SAM3_DETECTOR, SAM3_PROCESSOR
    with SAM3_MODEL_LOCK:
        if SAM3_DETECTOR is None and SAM3_PROCESSOR is None:
            return False
        SAM3_DETECTOR = None
        SAM3_PROCESSOR = None
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True


def _run_resident_refine_job(
    job_id: str,
    directory: Path,
    video_path: Path,
    semantic_prompt: str,
    frame_id: str | None,
) -> None:
    job = JOBS[job_id]
    cancel_event = job["cancel_event"]
    return_code = 1
    try:
        with SAM3_MODEL_LOCK:
            if cancel_event.is_set():
                raise InterruptedError("Task cancelled before SAM3 refinement")
            was_loaded = (
                SAM3_DETECTOR is not None
                and SAM3_PROCESSOR is not None
                and SAM3_DETECTOR.inst_interactive_predictor is not None
            )
            _append_job_log(job, PROGRESS_PREFIX + json.dumps({
                "percent": 5,
                "message": "复用常驻 SAM3" if was_loaded else "首次加载 SAM3",
            }, ensure_ascii=False))
            detector, processor = _resident_sam3(require_interactivity=True)

            from stage1_track_select import refine_manual_boxes

            def report_progress(current: int, total: int) -> None:
                if cancel_event.is_set():
                    raise InterruptedError("Task cancelled during SAM3 refinement")
                _append_job_log(job, PROGRESS_PREFIX + json.dumps({
                    "percent": 10 + 90 * current / max(1, total),
                    "message": f"原生框点细化 {current}/{total}",
                }, ensure_ascii=False))

            with EDIT_LOCK:
                refined = refine_manual_boxes(
                    video_path,
                    detector,
                    processor,
                    semantic_prompt=semantic_prompt,
                    progress_callback=report_progress,
                    discovery_frame_id_filter=frame_id,
                    directory_override=directory,
                )
            _append_job_log(job, f"SAM3 refined {refined} manual box(es).")
            _append_job_log(job, PROGRESS_PREFIX + json.dumps({
                "percent": 100,
                "message": f"原生框点细化完成：{refined} 个人工框",
            }, ensure_ascii=False))
            return_code = 0
    except InterruptedError as exc:
        job["cancel_requested"] = True
        _append_job_log(job, str(exc))
        return_code = 130
    except Exception:
        _append_job_log(job, traceback.format_exc())
        return_code = 1
    finally:
        job["return_code"] = return_code


def _run_resident_keyframe_job(
    job_id: str,
    directory: Path,
    video_path: Path,
    timestamp_seconds: float,
) -> None:
    """Extract a chosen frame, discover objects, and append a review keyframe."""
    job = JOBS[job_id]
    cancel_event = job["cancel_event"]
    candidate_path = directory / f".keyframe-{job_id}.jpg"
    return_code = 1
    snapshot_created = False
    try:
        from stage1_track_select import (
            detect_first_frame,
            discovery_frame_id,
            discovery_frame_metadata,
            enhance_frame_to_2k,
            extract_source_frame_image,
            _video_stream_geometry,
        )

        manifest, state = _load_review_state(directory)
        source_fps, _, _ = _video_stream_geometry(video_path)
        duration = _video_duration_seconds(video_path)
        timestamp_seconds = min(timestamp_seconds, max(0.0, duration - 1 / source_fps))
        source_frame_index = max(0, round(timestamp_seconds * source_fps))
        frame_id = discovery_frame_id(source_frame_index)
        if any(
            item["frame_id"] == frame_id for item in _manifest_review_frames(manifest)
        ):
            raise RuntimeError(
                f"源帧 {source_frame_index} 已经是发现关键帧，请选择其他时间"
            )
        _append_job_log(job, PROGRESS_PREFIX + json.dumps({
            "percent": 5,
            "message": f"正在提取 {source_frame_index / source_fps:.1f}s 关键帧",
        }, ensure_ascii=False))
        extract_source_frame_image(video_path, source_frame_index, candidate_path)
        enhancement = enhance_frame_to_2k(candidate_path)
        if cancel_event.is_set():
            raise InterruptedError("Task cancelled before keyframe discovery")

        with SAM3_MODEL_LOCK:
            was_loaded = SAM3_DETECTOR is not None and SAM3_PROCESSOR is not None
            _append_job_log(job, PROGRESS_PREFIX + json.dumps({
                "percent": 15,
                "message": "复用常驻 SAM3" if was_loaded else "首次加载 SAM3",
            }, ensure_ascii=False))
            detector, processor = _resident_sam3()
            robot_filter = manifest.get("robot_arm_filter", {})
            prompt = str(manifest.get("prompt") or "object")
            prompts = manifest.get("prompts")
            if not isinstance(prompts, list) or not prompts:
                from stage1_track_select import semantic_discovery_prompts

                prompts = semantic_discovery_prompts(video_path, prompt)
            threshold = float(manifest.get("threshold", 0.2))
            detections, robot_report = detect_first_frame(
                candidate_path,
                detector,
                processor,
                prompts,
                threshold,
                exclude_robot_arms=bool(robot_filter.get("enabled", True)),
                robot_arm_threshold=float(robot_filter.get("threshold", 0.10)),
                robot_arm_overlap=float(robot_filter.get("overlap_threshold", 0.50)),
            )
        if cancel_event.is_set():
            raise InterruptedError("Task cancelled after keyframe discovery")

        _append_job_log(job, PROGRESS_PREFIX + json.dumps({
            "percent": 85,
            "message": f"SAM3 发现 {len(detections)} 个候选，正在保存",
        }, ensure_ascii=False))
        with EDIT_LOCK:
            _snapshot_review_state(directory)
            snapshot_created = True
            current_frame_path = resolve_project_path(manifest["frame"])
            frame_path = current_frame_path.parent / f"source_{source_frame_index:06d}.jpg"
            candidate_path.replace(frame_path)
            metadata = discovery_frame_metadata(
                video_path, source_frame_index, "manual_keyframe_append"
            )
            metadata["image_representation"] = "realesrgan_2k"
            metadata["super_resolution"] = enhancement
            frame_record = {
                **metadata,
                "frame_id": frame_id,
                "frame": portable_path(frame_path),
                "robot_arm_filter": robot_report,
                "boundary_filter": robot_report.get(
                    "boundary_filter", {"enabled": True}
                ),
            }
            appended_state = list(state)
            for detection in detections:
                appended_state.append(({
                    "score": float(detection["score"]),
                    "prompt": detection.get("prompt", prompt),
                    "matched_prompts": detection.get("matched_prompts", []),
                    "source": "sam3_appended_keyframe",
                    "discovery_frame_id": frame_id,
                    "source_frame_index": source_frame_index,
                    "source_frame": portable_path(frame_path),
                }, detection["mask"].astype(bool)))
            updated_manifest = dict(manifest)
            updated_manifest["prompts"] = prompts
            updated_manifest["prompt_strategy"] = PROMPT_STRATEGY
            updated_manifest["discovery_frames"] = [
                *_manifest_review_frames(manifest), frame_record
            ]
            updated_manifest["active_discovery_frame_id"] = frame_id
            _write_review_state(
                directory, updated_manifest, appended_state
            )
        _append_job_log(job, PROGRESS_PREFIX + json.dumps({
            "percent": 100,
            "message": f"已追加关键帧：{source_frame_index / source_fps:.1f}s，"
                       f"新增 {len(detections)} 个候选",
        }, ensure_ascii=False))
        return_code = 0
    except InterruptedError as exc:
        job["cancel_requested"] = True
        _append_job_log(job, str(exc))
        return_code = 130
    except Exception:
        if snapshot_created:
            try:
                with EDIT_LOCK:
                    _restore_latest_snapshot(directory)
            except Exception:
                _append_job_log(job, "Failed to restore keyframe snapshot:\n" + traceback.format_exc())
        _append_job_log(job, traceback.format_exc())
        return_code = 1
    finally:
        if candidate_path.is_file():
            candidate_path.unlink()
        job["return_code"] = return_code


def _parse_progress(log_text: str) -> dict | None:
    for fragment in reversed(log_text.split(PROGRESS_PREFIX)[1:]):
        candidate = fragment.splitlines()[0].strip().strip("\r")
        try:
            parsed = json.loads(candidate)
            return {
                "percent": float(parsed["percent"]),
                "message": str(parsed["message"]),
            }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return None


def _stop_job_process(job: dict) -> None:
    """Stop a model job and every child process it created."""
    process = job.get("process")
    if process is None:
        if not _job_is_running(job):
            return
        job["cancel_requested"] = True
        job["cancel_event"].set()
        _append_job_log(job, "Task cancellation requested by user.")
        return
    if process.poll() is not None:
        return
    job["cancel_requested"] = True
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
    try:
        with job["log_path"].open("a") as log_file:
            log_file.write("\nTask cancelled by user.\n")
    except OSError:
        pass


class ReviewAction(BaseModel):
    session: str
    action: Literal[
        "add_box", "add_point", "add_negative_point", "clear_points", "merge",
        "delete", "delete_keyframe", "undo",
    ]
    object_ids: list[int] = Field(default_factory=list)
    box: list[float] | None = None
    point: list[float] | None = None
    frame_id: str | None = None


class ReviewJobRequest(BaseModel):
    session: str
    kind: Literal["refine", "track", "keyframe"]
    timestamp_seconds: float | None = Field(default=None, ge=0)
    frame_id: str | None = None
    quality_sharpness: float = Field(default=0.45, ge=0)
    quality_area: float = Field(default=0.20, ge=0)
    quality_confidence: float = Field(default=0.15, ge=0)
    quality_stability: float = Field(default=0.10, ge=0)
    quality_boundary: float = Field(default=0.10, ge=0)
    quality_min_relative_area: float = Field(default=0.25, ge=0, le=1)
    quality_min_stability: float = Field(default=0.50, ge=0, le=1)
    quality_min_sharpness_quantile: float = Field(default=0.10, ge=0, le=1)


class ReviewBatchTrackRequest(BaseModel):
    quality_sharpness: float = Field(default=0.45, ge=0)
    quality_area: float = Field(default=0.20, ge=0)
    quality_confidence: float = Field(default=0.15, ge=0)
    quality_stability: float = Field(default=0.10, ge=0)
    quality_boundary: float = Field(default=0.10, ge=0)
    quality_min_relative_area: float = Field(default=0.25, ge=0, le=1)
    quality_min_stability: float = Field(default=0.50, ge=0, le=1)
    quality_min_sharpness_quantile: float = Field(default=0.10, ge=0, le=1)


class DedupDecision(BaseModel):
    pair_id: str
    decision: Literal["merge", "reject", "pending"]
    canonical_instance_id: str | None = None


class DedupClusterDecision(BaseModel):
    instance_ids: list[str] = Field(min_length=2)
    selected_ids: list[str] = Field(default_factory=list)
    decision: Literal["merge", "reject", "merge_selected", "exclude_selected"]


class DedupSettings(BaseModel):
    clip_recall_threshold: float = Field(ge=-1, le=1)
    attribute_threshold: float = Field(default=0.50, ge=0, le=1)


class DedupTreeMove(BaseModel):
    instance_id: str
    target_cluster_id: str | None = None
    target_node_id: str | None = None


class DedupTreeTrash(BaseModel):
    instance_id: str


class DedupTreeTrashMany(BaseModel):
    instance_ids: list[str] = Field(min_length=1)


class DedupTreeRegenerate(BaseModel):
    clip_threshold: float = Field(default=0.75, ge=-1, le=1)
    attribute_threshold: float = Field(default=0.50, ge=0, le=1)


class DedupTreeCreateNode(BaseModel):
    compact: bool = False
    parent_id: str
    name: str = Field(min_length=1, max_length=80)


class DedupTreeRenameNode(BaseModel):
    compact: bool = False
    node_id: str
    name: str = Field(min_length=1, max_length=80)


class DedupTreeDeleteNode(BaseModel):
    compact: bool = False
    node_id: str


class DedupTreeRenameCluster(BaseModel):
    compact: bool = False
    cluster_id: str
    name: str = Field(min_length=1, max_length=80)


class AttributeUpdate(BaseModel):
    attributes: dict


class DedupTreeClusterAttributes(BaseModel):
    compact: bool = False
    name: str | None = Field(default=None,min_length=1,max_length=80)
    attributes: dict[str, str]


class DedupTreeCreateCluster(BaseModel):
    node_id: str
    name: str = Field(default='新建物体簇',min_length=1,max_length=80)
    compact: bool = False


class DedupTreeClusterAction(BaseModel):
    compact: bool = False


class DedupTreeClusterMove(DedupTreeClusterAction):
    node_id: str


class DedupTreeUndoRequest(BaseModel):
    compact: bool = False


class DedupTreeObjectUpdate(BaseModel):
    compact: bool = False
    name: str = Field(min_length=1, max_length=80)
    attributes: dict[str, str]


class ObjectLinkDecision(BaseModel):
    selected_ids: list[str] = Field(default_factory=list)
    ignored: bool = False


class VlmRunRequest(BaseModel):
    tracker: Literal["sam3"] = "sam3"
    force: bool = False
    limit: int = Field(default=0, ge=0)
    tree_action: Literal["dedup", "undo", "chinese", "simplify", "update", "identity", "identity_classify", "fixed", "full", "prune", "recover_attributes", "texture"] | None = None


def _review_sessions() -> list[dict]:
    sessions = []
    for manifest_path in sorted(TRACKS_DIR.rglob("initial_sam3_sr_2k/manifest.json")):
        directory = manifest_path.parent
        try:
            key = directory.relative_to(TRACKS_DIR).as_posix()
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        sessions.append({
            "key": key,
            "label": key.removesuffix("/initial_sam3_sr_2k"),
            "object_count": len(manifest.get("objects", [])),
            "tracker_dirty": bool(manifest.get("tracker_dirty", False)),
        })
    return sessions


def _resolve_review_session(key: str) -> Path:
    try:
        directory = (TRACKS_DIR / key).resolve()
        directory.relative_to(TRACKS_DIR.resolve())
    except (ValueError, OSError):
        raise HTTPException(status_code=400, detail="审核数据路径无效")
    if directory.name != "initial_sam3_sr_2k" or not (directory / "manifest.json").is_file():
        raise HTTPException(status_code=404, detail="找不到该审核数据")
    return directory


def _load_review_state(directory: Path) -> tuple[dict, list[tuple[dict, np.ndarray]]]:
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest.pop("top_background_filter", None)
        for frame in manifest.get("discovery_frames", []):
            if isinstance(frame, dict):
                frame.pop("top_background_filter", None)
        state = []
        shape = None
        for item in manifest.get("objects", []):
            mask_path = directory / Path(item["mask"]).name
            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert("L")) > 127
            if shape is not None and mask.shape != shape:
                raise ValueError("Mask sizes do not match")
            shape = mask.shape
            cleaned = dict(item)
            cleaned.pop("review_hidden", None)
            cleaned.pop("filter_reason", None)
            cleaned.pop("spatial_filter_metrics", None)
            state.append((cleaned, mask))
        return manifest, state
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Invalid mask manifest: {exc}")


def _manifest_review_frames(manifest: dict) -> list[dict]:
    """Normalize legacy single-frame and current multi-keyframe manifests."""
    from stage1_track_select import manifest_discovery_frames

    return manifest_discovery_frames(manifest)


def _item_frame_id(item: dict, manifest: dict) -> str:
    frames = _manifest_review_frames(manifest)
    default_id = frames[0]["frame_id"] if frames else "source_000000"
    return str(item.get("discovery_frame_id") or default_id)


def _mask_bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask)
    if not len(xs):
        raise HTTPException(status_code=400, detail="空掩码不能保存")
    return [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]


def _snapshot_review_state(directory: Path) -> None:
    history = directory / ".history"
    snapshot = history / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-") + uuid.uuid4().hex[:8]
    )
    snapshot.mkdir(parents=True)
    shutil.copy2(directory / "manifest.json", snapshot / "manifest.json")
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        frame_path = resolve_project_path(manifest["frame"])
        shutil.copy2(frame_path, snapshot / "discovery_frame.jpg")
        extraction = frame_path.parent / "extraction.json"
        if extraction.is_file():
            extraction_data = json.loads(extraction.read_text())
            extraction_data.update(manifest.get("discovery_frame", {}))
            extraction_data["method"] = manifest.get(
                "frame_extraction_method", extraction_data.get("method")
            )
            (snapshot / "extraction.json").write_text(
                json.dumps(extraction_data, indent=2, ensure_ascii=False)
            )
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    for mask_path in directory.glob("object_*.png"):
        shutil.copy2(mask_path, snapshot / mask_path.name)


def _write_review_state(
    directory: Path, manifest: dict, state: list[tuple[dict, np.ndarray]]
) -> None:
    temp_dir = directory / (".editing-" + uuid.uuid4().hex)
    temp_dir.mkdir()
    objects = []
    existing_ids = {
        int(item["object_id"])
        for item, _ in state
        if isinstance(item.get("object_id"), int) and int(item["object_id"]) >= 0
    }
    next_object_id = max(
        int(manifest.get("next_object_id", 0)),
        max(existing_ids, default=-1) + 1,
    )
    assigned_ids = set()
    try:
        for item, mask in state:
            candidate_id = item.get("object_id")
            if (
                isinstance(candidate_id, int)
                and candidate_id >= 0
                and candidate_id not in assigned_ids
            ):
                object_id = candidate_id
            else:
                while next_object_id in assigned_ids:
                    next_object_id += 1
                object_id = next_object_id
                next_object_id += 1
            assigned_ids.add(object_id)
            mask_name = f"object_{object_id:04d}.png"
            Image.fromarray((mask * 255).astype(np.uint8)).save(temp_dir / mask_name)
            saved = dict(item)
            saved.update({
                "object_id": object_id,
                "mask": mask_name,
                "bbox": _mask_bbox(mask),
            })
            objects.append(saved)

        updated = dict(manifest)
        updated["objects"] = objects
        updated["next_object_id"] = next_object_id
        updated["revision"] = int(manifest.get("revision", 0)) + 1
        updated["edited_at"] = datetime.now(timezone.utc).isoformat()
        updated["tracker_dirty"] = True
        (temp_dir / "manifest.json").write_text(
            json.dumps(updated, indent=2, ensure_ascii=False)
        )

        expected = {item["mask"] for item in objects}
        for path in temp_dir.glob("object_*.png"):
            path.replace(directory / path.name)
        for old_path in directory.glob("object_*.png"):
            if old_path.name not in expected:
                old_path.unlink()
        (temp_dir / "manifest.json").replace(directory / "manifest.json")
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def _restore_latest_snapshot(directory: Path) -> None:
    history = directory / ".history"
    snapshots = sorted(path for path in history.glob("*") if path.is_dir())
    if not snapshots:
        raise HTTPException(status_code=409, detail="没有可以撤销的操作")
    snapshot = snapshots[-1]
    for path in directory.glob("object_*.png"):
        path.unlink()
    for path in snapshot.glob("object_*.png"):
        shutil.copy2(path, directory / path.name)
    if (snapshot / "discovery_frame.jpg").is_file():
        restored_manifest = json.loads((snapshot / "manifest.json").read_text())
        frame_path = resolve_project_path(restored_manifest["frame"])
        shutil.copy2(snapshot / "discovery_frame.jpg", frame_path)
        if (snapshot / "extraction.json").is_file():
            shutil.copy2(snapshot / "extraction.json", frame_path.parent / "extraction.json")
    shutil.copy2(snapshot / "manifest.json", directory / "manifest.json")
    shutil.rmtree(snapshot)


def _review_payload(key: str, directory: Path, frame_id: str | None = None) -> dict:
    manifest, state = _load_review_state(directory)
    frames = _manifest_review_frames(manifest)
    if not frames:
        raise HTTPException(status_code=500, detail="审核记录中没有发现关键帧")
    frames_by_id = {item["frame_id"]: item for item in frames}
    requested_frame_id = str(
        frame_id or manifest.get("active_discovery_frame_id") or frames[0]["frame_id"]
    )
    if requested_frame_id not in frames_by_id:
        raise HTTPException(status_code=404, detail="找不到发现关键帧")
    active_frame = frames_by_id[requested_frame_id]
    try:
        frame_path = resolve_project_path(active_frame["frame"])
        frame_relative = frame_path.relative_to(TRACKS_DIR.resolve()).as_posix()
        frame_url = f"/tracks/{frame_relative}?v={frame_path.stat().st_mtime_ns}"
    except (KeyError, ValueError, OSError):
        raise HTTPException(status_code=500, detail="发现关键帧不在跟踪数据目录内")
    objects = []
    for item, mask in state:
        if _item_frame_id(item, manifest) != requested_frame_id:
            continue
        object_id = int(item["object_id"])
        mask_path = directory / Path(item["mask"]).name
        payload = {
            "object_id": object_id,
            "mask_url": f"/tracks/{key}/{mask_path.name}?v={mask_path.stat().st_mtime_ns}",
            "bbox": _mask_bbox(mask),
            "score": float(item.get("score", 1.0)),
            "source": item.get("source", "sam3"),
            "prompt": str(item.get("prompt", "object")),
            "prompt_zh": prompt_zh(item.get("prompt", "object")),
            "matched_prompts": [
                {
                    "prompt": str(match.get("prompt", "object")),
                    "prompt_zh": prompt_zh(match.get("prompt", "object")),
                    "score": float(match.get("score", 0.0)),
                }
                for match in item.get("matched_prompts", [])
                if isinstance(match, dict)
            ],
            "prompt_points": [
                [float(point[0]), float(point[1])]
                for point in item.get("prompt_points", [])
                if isinstance(point, (list, tuple)) and len(point) == 2
            ],
            "prompt_negative_points": [
                [float(point[0]), float(point[1])]
                for point in item.get("prompt_negative_points", [])
                if isinstance(point, (list, tuple)) and len(point) == 2
            ],
        }
        objects.append(payload)
    extracted_prompts = []
    seen_prompts = set()
    for value in manifest.get("prompts", []):
        prompt = str(value).strip()
        if not prompt or prompt.lower() == "object" or prompt.lower() in seen_prompts:
            continue
        seen_prompts.add(prompt.lower())
        extracted_prompts.append({"prompt": prompt, "prompt_zh": prompt_zh(prompt)})
    video_path, _ = _session_video_and_fps(directory)
    return {
        "key": key,
        "frame_url": frame_url,
        "active_frame_id": requested_frame_id,
        "active_discovery_frame": active_frame,
        "discovery_frames": [{
            **item,
            "object_count": sum(
                _item_frame_id(obj, manifest) == item["frame_id"]
                for obj, _ in state
            ),
        } for item in frames],
        "objects": objects,
        "extracted_prompts": extracted_prompts,
        "total_object_count": len(state),
        "revision": int(manifest.get("revision", 0)),
        "tracker_dirty": bool(manifest.get("tracker_dirty", False)),
        "discovery_frame": active_frame,
        "video_duration_seconds": _video_duration_seconds(video_path),
        "robot_arm_filter": active_frame.get(
            "robot_arm_filter", manifest.get("robot_arm_filter", {})
        ),
        "can_undo": any((directory / ".history").glob("*")),
    }


def _session_video_and_fps(directory: Path) -> tuple[Path, float]:
    extraction_path = directory.parent / "frames" / "extraction.json"
    if not extraction_path.is_file():
        extraction_path = directory.parent / "first_frame_sr_2k" / "extraction.json"
    if not extraction_path.is_file():
        extraction_path = directory.parent / "first_frame" / "extraction.json"
    try:
        metadata = json.loads(extraction_path.read_text())
        video_path = resolve_project_path(metadata["source"])
        sample_fps = float(metadata.get("sample_fps", 1.0))
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"关键帧提取信息无效：{exc}")
    if not video_path.is_file() or sample_fps <= 0:
        raise HTTPException(status_code=500, detail="源视频或采样帧率无效")
    return video_path, sample_fps


def _video_duration_seconds(video_path: Path) -> float:
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ], capture_output=True, text=True)
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        duration = 0.0
    return max(0.0, duration)


def load_library():
    if not LIBRARY_INDEX.exists():
        return {}
    from stage4_dedup import items_fingerprint, load_attributes

    try:
        state = json.loads(LIBRARY_STATE.read_text())
        current = items_fingerprint(load_attributes())
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=f"物体库状态不可验证，请重新建库：{exc}")
    if state.get("source_fingerprint") != current:
        raise HTTPException(status_code=409, detail="物体库已过期，请补全属性并重新生成类别树")
    with open(LIBRARY_INDEX) as f:
        return json.load(f)


ATTRIBUTE_VALUE_ZH = {
    "color": {
        "gray": "灰色", "white": "白色", "black": "黑色", "brown": "棕色",
        "green": "绿色", "blue": "蓝色", "cream": "奶油色", "jet black": "纯黑色",
        "orange": "橙色", "yellow": "黄色", "red": "红色", "bright red": "亮红色",
        "bright yellow": "亮黄色", "pink": "粉色", "dark gray": "深灰色",
        "bright blue": "亮蓝色", "charcoal black": "炭黑色", "silver": "银色",
        "purple": "紫色", "bright green": "亮绿色", "bright orange": "亮橙色",
        "bright white": "亮白色", "transparent or translucent": "透明或半透明",
        "off-white": "米白色", "burgundy": "酒红色", "gold": "金色",
        "multicolored": "多色", "beige": "米色", "light gray": "浅灰色",
        "dark green": "深绿色", "reddish brown": "红棕色", "dark brown": "深棕色",
        "bright purple": "亮紫色", "varied multicolor": "多种颜色", "dark blue": "深蓝色",
    },
    "material": {
        "plastic": "塑料", "metal": "金属", "wood": "木材", "organic material": "有机材料",
        "food material": "食品材料", "steel": "钢", "textile": "织物", "paper": "纸",
        "rigid plastic": "硬质塑料", "ceramic": "陶瓷", "stone": "石材", "glass": "玻璃",
        "synthetic textile": "合成织物", "plant material": "植物材料",
        "flexible plastic": "柔性塑料", "leather": "皮革", "plastic foam": "塑料泡沫",
        "copper": "铜", "clear plastic": "透明塑料", "iron": "铁",
        "solid wood": "实木", "rubber": "橡胶",
    },
    "shape": {
        "cuboid": "长方体", "spherical": "球形", "cylindrical": "圆柱形",
        "solid volumetric": "立体块状", "rod-like": "杆状", "bowl-like": "碗状",
        "elongated": "细长形", "bottle-like": "瓶状", "tray-like": "托盘状",
        "soft or deformable": "柔软可变形", "irregular solid": "不规则立体",
        "flat or planar": "扁平形", "cup-like": "杯状", "triangular flat": "扁平三角形",
        "hollow container form": "中空容器形", "articulated or multipart": "关节式或多部件",
        "conical": "圆锥形", "box-like": "盒状", "folded": "折叠形",
        "rectangular flat": "扁平长方形", "bag-like": "袋状", "jointed": "连接关节形",
        "tube-like": "管状", "circular flat": "扁平圆形", "strip-like": "带状",
        "crumpled": "揉皱形", "oval flat": "扁平椭圆形", "rope-like": "绳状", "hinged": "铰接形",
    },
    "texture": {
        "smooth glossy": "光滑有光泽", "smooth": "光滑", "fabric-like": "织物质感",
        "woven": "编织纹理", "visibly patterned": "明显图案", "rough": "粗糙",
        "perforated": "有孔", "ridged or grooved": "有棱或凹槽", "wrinkled": "褶皱",
        "spotted": "斑点纹理", "porous or perforated": "多孔", "striped": "条纹",
        "spongy": "海绵质感", "checkered": "格纹", "gritty": "颗粒粗糙",
        "fuzzy": "绒毛质感", "ribbed": "罗纹", "smooth matte": "光滑哑光",
    },
}


def _chinese_attributes(item: dict) -> dict:
    """Return Chinese-only attribute values for pages used by annotators."""
    translated = item.get("attributes_zh", {}) if isinstance(item, dict) else {}
    sources = item.get("source_instances", []) if isinstance(item, dict) else []
    sources = sources if isinstance(sources, list) else []
    result = {}
    raw_attributes = item.get("attributes", {}) if isinstance(item, dict) else {}
    for key in ("category", "color", "size", "material", "shape", "texture"):
        value = str(translated.get(key, "")).strip()
        if not value:
            source_values = [
                str(source.get("attributes_zh", {}).get(key, "")).strip()
                for source in sources if isinstance(source, dict)
            ]
            source_values = [candidate for candidate in source_values if candidate]
            if source_values:
                value = Counter(source_values).most_common(1)[0][0]
        if not value:
            raw_value = str(raw_attributes.get(key, "")).strip()
            if key == "category":
                tree_path = item.get("tree_category_path_zh", [])
                if isinstance(tree_path, list) and tree_path:
                    value = str(tree_path[-1]).strip()
                if not value:
                    value = str(
                        item.get("tree_cluster_name") or item.get("display_name_zh") or ""
                    ).strip()
                if not value:
                    source_names = [
                        str(source.get("display_name_zh", "")).strip()
                        for source in sources if isinstance(source, dict)
                    ]
                    source_names = [candidate for candidate in source_names if candidate]
                    if source_names:
                        value = Counter(source_names).most_common(1)[0][0]
                if not value and raw_value:
                    value = _category_filter_label(raw_value)
            elif key == "size" and not raw_value:
                value = "未标注"
            else:
                value = ATTRIBUTE_VALUE_ZH.get(key, {}).get(raw_value.lower(), "")
                if not value and raw_value.lower() == "unknown":
                    value = "未知"
                elif not value and raw_value:
                    value = f"待翻译：{raw_value}"
                elif not value:
                    value = "未标注"
            if not value:
                value = "待核对"
        result[key] = value
    return result


def _category_filter_label(value: object) -> str:
    raw = " ".join(str(value or "").split())
    if not raw or raw == "?":
        return "待核对类别"
    if raw.lower() in {"manual_box", "manual_merge", "interactive_box_points"}:
        return "待核对物体"
    translated = prompt_zh(raw)
    return translated if translated != "待核对物体" else f"待翻译：{raw}"


def _category_filter_labels(objects: list[dict]) -> dict:
    """Prefer a generic translation, then reuse existing Chinese annotations."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in objects:
        grouped[str(item.get("attributes", {}).get("category", "?"))].append(item)
    labels = {}
    for raw, members in grouped.items():
        generic = _category_filter_label(raw)
        if not generic.startswith("待翻译："):
            labels[raw] = generic
            continue
        candidates = []
        for item in members:
            path = item.get("tree_category_path_zh", [])
            if isinstance(path, list) and path:
                candidates.append(str(path[-1]).strip())
            candidates.extend([
                str(item.get("tree_cluster_name", "")).strip(),
                str(item.get("display_name_zh", "")).strip(),
            ])
            candidates.extend(
                str(source.get("display_name_zh", "")).strip()
                for source in item.get("source_instances", [])
                if isinstance(source, dict)
            )
        candidates = [candidate for candidate in candidates if candidate]
        labels[raw] = Counter(candidates).most_common(1)[0][0] if candidates else generic
    return labels


def _write_json_atomic(path: Path, data) -> None:
    tx=_EDIT_TRANSACTION.get()
    if tx is not None:return tx.write_json(path,data)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temp.replace(path)


def _restore_file(path: Path, previous: bytes | None) -> None:
    """Rollback a state file after a dependent rebuild fails."""
    if previous is None:
        if path.exists():
            path.unlink()
        return
    temp = path.with_name(path.name + ".rollback-" + uuid.uuid4().hex)
    temp.write_bytes(previous)
    temp.replace(path)


def _dedup_settings() -> dict:
    defaults = {
        "clip_recall_threshold": 0.88,
        "attribute_threshold": 0.50,
    }
    if not DEDUP_CANDIDATES.is_file():
        return defaults
    try:
        stored = json.loads(DEDUP_CANDIDATES.read_text())
        return {key: float(stored.get(key, value)) for key, value in defaults.items()}
    except (json.JSONDecodeError, TypeError, ValueError):
        return defaults


def _run_library_build(
    settings: dict | None = None, reuse_candidates: bool = False
) -> str:
    _unload_resident_sam3()
    settings = settings or _dedup_settings()
    environment = os.environ.copy()
    environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    command = [
        sys.executable, str(BASE_DIR / "stage4_dedup.py"),
        "--clip-recall-threshold", str(settings["clip_recall_threshold"]),
        "--attribute-threshold", str(settings["attribute_threshold"]),
    ]
    if reuse_candidates:
        command.append("--reuse-candidates")
    try:
        result = subprocess.run(
            command,
            cwd=BASE_DIR,
            env=environment,
            capture_output=True,
            text=True,
            timeout=3600,
        )
    except subprocess.TimeoutExpired as exc:
        output = ((exc.stderr or "") or (exc.stdout or ""))
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        raise HTTPException(
            status_code=504,
            detail=(output[-1500:] + "\n完整建库运行超过1小时，已停止。")[-2000:],
        ) from exc
    if result.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail=(result.stderr or result.stdout or "Library rebuild failed")[-2000:],
        )
    return result.stdout


def _track_image_url(path_text: str) -> str:
    path = resolve_project_path(path_text)
    try:
        relative = path.relative_to(TRACKS_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=500, detail=f"Invalid tracked image: {path_text}")
    return "/tracks/" + relative.as_posix()


def _versioned_track_image_url(path: Path) -> str:
    """Return a static image URL that changes whenever the file is replaced.

    Tracking reruns intentionally reuse the same object directory.  Without a
    version token, a reviewer can keep seeing an older crop from the browser
    cache even though the context image and the file on disk are already new.
    """
    url = _track_image_url(portable_path(path))
    try:
        stat = path.stat()
    except OSError:
        return url
    return f"{url}?v={stat.st_mtime_ns:x}-{stat.st_size:x}"


@app.get("/dedup", response_class=HTMLResponse)
def dedup_page():
    if not DEDUP_TEMPLATE.is_file():
        return HTMLResponse("<h1>找不到去重审核页面模板</h1>", status_code=500)
    return HTMLResponse(DEDUP_TEMPLATE.read_text())


def _dedup_tree_items() -> dict[str, dict]:
    from stage4_dedup import load_attributes

    try:return {item["instance_id"]: item for item in load_attributes()}
    except RuntimeError as exc:
        if 'No valid VLM attribute entries found' in str(exc):return {}
        raise


def _dedup_tree_object(item: dict, library_name: str | None = None) -> dict:
    best_path = resolve_project_path(item["best_quality_path"])
    lossless_preview = best_path.with_suffix(".png")
    preview_path = lossless_preview if lossless_preview.is_file() else best_path
    source_nouns = []
    # Identity names/descriptions are translated in one final batch after all
    # English classification and attribute calls finish.
    display_name_zh = str(item.get("display_name_zh", "")).strip()
    matched_prompts = item.get("matched_prompts", [])
    sam_name_candidates = item.get("sam_name_candidates", [])
    review_source_prompts = item.get("review_source_prompts", [])
    selected_candidate = ""
    try:
        selected_number = int(item.get("selected_sam_candidate_number", 0) or 0)
    except (TypeError, ValueError):
        selected_number = 0
    if (
        isinstance(sam_name_candidates, list)
        and 1 <= selected_number <= len(sam_name_candidates)
    ):
        selected_candidate = " ".join(
            str(sam_name_candidates[selected_number - 1]).strip().split()
        )
    scene_candidates = [
        *(
            review_source_prompts
            if isinstance(review_source_prompts, list)
            else []
        ),
    ]
    candidates = [
        *((candidate, "scene_candidate") for candidate in scene_candidates),
    ]
    for candidate, source_type in candidates:
        if isinstance(candidate, dict):
            candidate = candidate.get("prompt") or candidate.get("name")
        text = " ".join(str(candidate or "").strip().split())
        if text.lower() in {
            "object", "manual_box", "manual_merge", "interactive_box_points",
        }:
            continue
        if text and text not in {entry["text"] for entry in source_nouns}:
            selected = bool(selected_candidate) and text == selected_candidate
            source_nouns.append({
                "text": text,
                # The identity translator can use the image/description and
                # legitimately render e.g. sponge as 百洁布, while the generic
                # prompt dictionary renders it as 海绵.  Use the final review
                # name for the selected source so the UI does not imply that
                # GLM ignored the candidate it actually selected.
                "text_zh": (
                    display_name_zh if selected and display_name_zh
                    else prompt_zh(text)
                ),
                "selected": selected,
                "source_type": source_type,
            })
    return {
        "instance_id": item["instance_id"],
        "name": library_name,
        "object_id": item["object_id"],
        "session_key": item["session_key"],
        "quality_score": item.get("representative_quality_score", 0.0),
        "attributes": item["attributes"],
        "display_name_zh": display_name_zh,
        "object_description_zh": str(
            item.get("object_description_zh", "")
        ).strip(),
        "attributes_zh": item.get("attributes_zh", {}),
        "category_path": item.get("category_path", []),
        "attribute_paths": item.get("attribute_paths", {}),
        "wordnet_warning": item.get("wordnet_warning"),
        "category_review": item.get("category_review"),
        "source_nouns": source_nouns,
        "best_url": "/api/dedup-tree/preview/" + quote(item['instance_id']) + "?style=context40-pad10",
        "context_url": f"/api/dedup-tree/context/{item['instance_id']}",
    }


@lru_cache(maxsize=1)
def _review_attribute_options() -> dict[str, list[dict[str, str]]]:
    """Return the single-level, mutually exclusive choices shown to reviewers."""
    try:
        taxonomy = json.loads(ATTRIBUTE_TAXONOMY.read_text())
        roots = taxonomy["attributes"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"属性选项文件无效：{exc}")
    result = {}
    for key in ("color", "size", "material", "shape", "texture"):
        children = roots.get(key, {}).get("children", [])
        result[key] = [
            {
                "value": str(child.get("label", "unknown")).strip(),
                "label": str(child.get("label_zh", "无法判断")).strip(),
                "id": str(child.get("id", "")).strip(),
            }
            for child in children if isinstance(child, dict)
        ]
    return result


WORDNET_FRIENDLY_ZH: dict[str, tuple[str, str]] = {
    # WordNet contains useful but rather academic intermediate categories.  Keep
    # their stable IDs and hierarchy, while presenting plain language to reviewers.
    "location.n.01": ("物体所在范围", "物体在空间中占据的位置或范围"),
    "region.n.01": ("物体占据的区域", "物体延伸或占据的一片空间"),
    "side.n.01": ("物体的一侧", "物体相对于中心的一边"),
    "moon.n.02": ("月亮形物体", "外形像月亮的物体"),
    "curio.n.01": ("特殊小物件", "外形或用途比较特别的小物件"),
    "remains.n.01": ("剩余或闲置物品", "使用后剩下或暂时闲置的物品"),
    "whole.n.02": ("完整物体", "作为一个整体存在的物体"),
    "artifact.n.01": ("人造物品", "由人制作或加工的物品"),
    "instrumentality.n.03": ("工具和设备", "用于完成某项工作的工具或设备"),
    "article.n.02": ("单件物品", "一件独立的物品"),
    "commodity.n.01": ("商品", "可以买卖或使用的物品"),
    # Missing translations found in the complete collector snapshot.
    "extremity.n.04": ("最外侧部位", "物体最外面或最远的一处"),
    "boundary.n.01": ("边界", "物体范围结束的线或表面"),
    "stalk.n.02": ("植物茎秆", "支撑植物、真菌或其一部分的细长结构"),
    "shard.n.01": ("硬质碎片", "易碎物品破裂后留下的一片"),
    "tabletop.n.01": ("桌面", "桌子顶部的水平工作面"),
    "mask.n.01": ("遮脸面具", "用于遮挡或隐藏面部的罩具"),
    "domino.n.03": ("半脸面具", "遮住上半张脸并留有眼孔的面具"),
    "bathroom.n.01": ("浴室", "带有浴缸或淋浴设施的房间"),
    "leader.n.01": ("带领者", "负责带领或指导他人的人"),
    "politician.n.02": ("政治人物", "参与政党政治活动的人"),
    # Plain names for academic or overly literal WordNet intermediates.
    "part.n.02": ("物体部件", "小于完整物体的一部分"),
    "piece.n.01": ("分离部件", "从完整物体中分离出来的一部分"),
    "device.n.01": ("专用设备", "为特定用途设计的设备"),
    "covering.n.02": ("保护罩", "用于保护、遮挡或隐藏其他物体的外罩"),
    "natural_object.n.01": ("天然物体", "自然形成而不是人工制作的物体"),
    "plant_part.n.01": ("植物部位", "植物或真菌的一部分"),
    "reproductive_structure.n.01": ("植物繁殖部位", "植物中参与繁殖的部位"),
    "discard.n.01": ("废弃物品", "被丢弃或不再使用的物品"),
    "structure.n.01": ("组合结构", "由多个部分建成或组合成的物体"),
    "stuff.n.02": ("未分类物品", "名称或类别暂时不明确的杂项物品"),
    "creation.n.02": ("人工制成品", "由人制作出来的物品"),
    "representation.n.02": ("实物模型或图像", "对人物或物体的有形呈现"),
    "doodad.n.01": ("名称待确认的小物件", "暂时不知道具体名称的小物件"),
    "growth.n.07": ("自然长成物", "自然生长出来的物体"),
    "thing.n.04": ("普通人造物品", "一件人工制作的物品"),
    "assembly.n.01": ("组装部件", "多个零件组装成的独立部件"),
    "set.n.13": ("成套用品", "配套使用的一组物品"),
    "plaything.n.01": ("玩具用品", "用于玩耍的物品"),
    # Give common Chinese homonyms distinct, useful names without “词义1/2”.
    "side.n.04": ("外侧表面", "物体外部的一侧表面"),
    "area.n.05": ("结构功能区", "结构中具有特定特点或功能的区域"),
    "person.n.01": ("人物", "一个具体的人"),
    "person.n.02": ("人的身体", "人的身体以及随身衣着"),
    "envelope.n.01": ("信件信封", "装信件或薄文件的扁平袋"),
    "envelope.n.02": ("外包装", "包在物体外面的包装或覆盖层"),
    "knife.n.01": ("切割刀具", "带刀刃和手柄的切割工具"),
    "knife.n.02": ("刀类武器", "带手柄、尖端和锋利刀刃的武器"),
    "spatula.n.01": ("窄刃锅铲", "带窄而有弹性铲面的锅铲"),
    "slice.n.06": ("涂抹刮刀", "用于涂抹油漆或油墨的刮刀"),
    "article_of_commerce.n.01": ("待售商品", "提供出售的单件商品"),
    "implement.n.01": ("实用工具", "用来完成具体操作的工具"),
    "appliance.n.02": ("家用或办公器具", "家中或办公室使用的耐用器具"),
    "instrument.n.01": ("专业器械", "需要一定技巧才能正确使用的器械"),
    "apparatus.n.01": ("成套设备", "为特定功能设计的一套设备"),
    "ware.n.01": ("同类制品", "同一类或同一种材料制成的物品"),
    "vessel.n.03": ("盛装容器", "用于盛放物品、尤其是液体的容器"),
    "holding_device.n.01": ("夹持固定器", "用于夹住或固定物体的装置"),
    "fixture.n.01": ("固定安装物", "牢固安装在一个位置上的物体"),
    "mat.n.07": ("表面保护垫", "垫在物体下方保护表面的小垫"),
    "cushion.n.03": ("填充软垫", "内部填充空气、羽毛或泡沫的软垫"),
    "bracket.n.04": ("墙面托架", "从墙面伸出、用于承托物体的支架"),
    "support.n.07": ("承重支架", "用于支撑物体或充当底座的结构"),
    "board.n.03": ("用途板", "为特定用途制作的平板"),
    "plate.n.02": ("板片", "金属、木材、玻璃或塑料制成的薄板"),
    "paring.n.02": ("削下的果蔬皮", "从水果或蔬菜上削下来的皮"),
    "peel.n.01": ("水果外皮", "水果外面的一层皮"),
    "rack.n.01": ("置物架", "用于放置物体的框架"),
    "shelf.n.01": ("搁板", "用于摆放物品的水平板面"),
    "weaponry.n.01": ("一组武器", "作为一个类别或整体看待的武器"),
    "weapon.n.01": ("单件武器", "用于战斗或狩猎的一件武器"),
    "light.n.02": ("照明灯具", "用于提供照明的装置"),
    "lamp.n.02": ("带灯泡的灯", "装有一个或多个灯泡的灯具"),
    "beaker.n.01": ("实验烧杯", "化学实验使用的平底玻璃或塑料杯"),
    "beaker.n.02": ("无柄杯", "通常没有把手的杯子"),
    "glassware.n.01": ("玻璃餐具", "玻璃制成的餐桌用品"),
    "glass.n.07": ("玻璃制品总类", "各种玻璃器皿的统称"),
    "ball.n.06": ("玩具球", "作为玩具使用的球形物体"),
    "ball.n.01": ("运动用球", "游戏或运动中击打、投掷或踢的球"),
    "electronic_device.n.01": ("单个电子装置", "通过电子方式实现功能的装置"),
    "electronic_equipment.n.01": ("电子设备总类", "由电子技术工作的设备"),
    "basin.n.01": ("盛物盆", "用于盛放食物或液体的碗状容器"),
    "tub.n.02": ("大开口盆", "盛放或储存液体的大型开口容器"),
    "bowl.n.01": ("盛物碗", "主要用于盛放食物或液体的圆形开口容器"),
    "bowl.n.03": ("餐碗", "用于上菜或进食的圆形开口餐具"),
    "bowl.n.08": ("小圆容器", "顶部开口、用于盛放物品的小型圆容器"),
    "component.n.03": ("可拆部件", "可从组合物体上分离或装回的部件"),
    "jar.n.01": ("广口罐", "圆柱形、广口且通常没有把手的容器"),
    "can.n.01": ("密封金属罐", "盛放食品、饮料或油漆的密封金属容器"),
    "surface.n.02": ("三维物体表面", "三维物体外部延伸的表面"),
    "surface.n.01": ("人造物外表面", "人造物外部的表面或表层材料"),
    "covering.n.01": ("天然覆盖层", "自然形成并覆盖或包裹物体的部分"),
    "footwear.n.01": ("穿戴鞋类", "穿在人脚上的服装类物品"),
    "footwear.n.02": ("护脚用品", "覆盖和保护人脚的用品"),
    # Replace slash-separated or literal labels with one clear reviewer term.
    "head.n.17": ("圆形块状物", "紧凑的圆形块状物体"),
    "mask.n.04": ("防护面罩", "戴在面部起保护作用的口罩或面具"),
    "sack.n.01": ("购物用纸塑袋", "盛放所购商品的纸袋或塑料袋"),
    "pot.n.01": ("带盖深锅", "通常带把手和盖子的深型烹饪容器"),
    "holder.n.01": ("物品托架", "用于托住或收纳物体的固定装置"),
    "bag.n.04": ("随身包", "携带钱和随身小物品的包"),
    "hanger.n.02": ("挂物架", "可以悬挂物品的架子或挂钩"),
    "bin.n.01": ("带盖收纳桶", "通常带盖子的箱形或桶形容器"),
    "motor.n.01": ("动力马达", "把其他形式的能量转换成机械运动的机器"),
    "snake.n.05": ("细长柔性物体", "细长、柔软并且外形像蛇的物体"),
    "ribbon.n.01": ("细长带状物", "外形像细线的长条物体"),
    "shiner.n.02": ("发亮物体", "自身发光或能明显反光的物体"),
    "twinkler.n.01": ("闪光物体", "断续发光或反光的物体"),
    "obstruction.n.01": ("通行障碍物", "会妨碍通行的结构或物体"),
    "projection.n.04": ("突出部位", "从物体表面向外伸出的部分"),
    "pill.n.01": ("药丸形物体", "外形像药丸的小型物体"),
    "square.n.07": ("方形物体", "外形呈正方形或近似方形的物体"),
    "line.n.18": ("细线状物体", "细长得像一条线的物体"),
    "floater.n.07": ("可漂浮物体", "能够漂浮在液体表面的物体"),
    "wall.n.02": ("墙状结构", "外形或作用类似墙面的结构"),
}


def _localized_category_nodes(nodes: list[dict], items: dict[str, dict]) -> list[dict]:
    """Choose one stable translation per WordNet ID and disambiguate homonyms."""
    labels: dict[str, Counter] = defaultdict(Counter)
    definitions: dict[str, Counter] = defaultdict(Counter)
    for item in items.values():
        for path_node in item.get("category_path", []):
            if not isinstance(path_node, dict):
                continue
            node_id = str(path_node.get("id", "")).strip()
            label_zh = str(path_node.get("label_zh", "")).strip()
            definition_zh = str(path_node.get("definition_zh", "")).strip()
            if node_id and label_zh:
                labels[node_id][label_zh] += 1
            if node_id and definition_zh:
                definitions[node_id][definition_zh] += 1
    localized = []
    for node in nodes:
        result = dict(node)
        node_id = str(node.get("id", ""))
        if result.get("manual_name"):
            # A reviewer rename always wins over generated/localized labels.
            pass
        elif node_id == "entity.n.01" and result.get("label_zh"):
            # The tree intentionally merges entity > physical entity > object
            # into this one explicit human-facing root.
            pass
        elif not str(result.get("label_zh", "")).strip() and labels[node_id]:
            result["label_zh"] = labels[node_id].most_common(1)[0][0]
        if (
            definitions[node_id]
            and not result.get("manual_name")
            and not str(result.get("definition_zh", "")).strip()
        ):
            result["definition_zh"] = definitions[node_id].most_common(1)[0][0]
        if node_id in WORDNET_FRIENDLY_ZH and not result.get("manual_name"):
            result["label_zh"], result["definition_zh"] = WORDNET_FRIENDLY_ZH[node_id]
        localized.append(result)
    # Names come from GLM's canonical noun/translation stages. Never invent
    # dictionary sense labels to disguise duplicate category nodes.
    for node in localized:
        if not node.get("manual_name") and node.get("label_zh"):
            node["display_label_zh"] = node["label_zh"]
    return localized


def _initial_cluster_name(members: list[dict], fallback: str = "物体组") -> str:
    """Create a concise Chinese name without overriding later manual names."""
    candidates = []
    for item in members:
        name = str(item.get("display_name_zh", "")).strip()
        if not name or name in {"待核对物体", "未命名物体"}:
            name = str(item.get("attributes_zh", {}).get("category", "")).strip()
        if not name or name in {"待核对", "待核对物体", "未命名物体"}:
            continue
        parts = []
        for key in ("color", "material"):
            value = str(item.get("attributes_zh", {}).get(key, "")).strip()
            if value and value not in {"待核对", "未知"} and value not in name:
                parts.append(value)
        candidates.append(" · ".join([*parts, name]))
    if candidates:
        return Counter(candidates).most_common(1)[0][0]
    return fallback


def _dedup_tree_payload(layout: dict) -> dict:
    items = _dedup_tree_items()
    preview_ids = set(layout.get("preview_instance_ids", []))
    if preview_ids:
        items = {
            instance_id: item for instance_id, item in items.items()
            if instance_id in preview_ids
        }
    # Attribute caches created by older runs may not contain detector prompts.
    # Merge those review-only fields from the current tracking manifests
    # without changing or rewriting either source file.
    from stage3_attribute import find_instances

    tracked = {item["instance_id"]: item for item in find_instances("sam3")}
    items = {
        instance_id: {**tracked.get(instance_id, {}), **item}
        for instance_id, item in items.items()
    }
    instance_names = {}
    try:
        for library_item in load_library().values():
            for source in library_item.get("source_instances", []):
                instance_names[source["instance_id"]] = library_item.get("name")
    except HTTPException:
        pass
    clusters = []
    assigned_ids = set()
    for cluster in layout.get("clusters", []):
        members = [
            _dedup_tree_object(items[instance_id], instance_names.get(instance_id))
            for instance_id in cluster.get("member_ids", [])
            if instance_id in items
        ]
        if not members and not (cluster.get('keep_empty') and not cluster.get('member_ids')):
            continue
        assigned_ids.update(item["instance_id"] for item in members)
        clusters.append({
            **cluster,
            # Automatic clusters are identified by category + exact attribute
            # signature. Do not invent a separate object-cluster name. Preserve
            # an existing manually entered label only.
            "display_name": str(cluster.get("display_name", "")).strip(),
            "members": members,
            "member_ids": [item["instance_id"] for item in members],
        })
    trash = [
        _dedup_tree_object(items[instance_id], instance_names.get(instance_id))
        for instance_id in layout.get("trash_instance_ids", [])
        if instance_id in items
    ]
    assigned_ids.update(item["instance_id"] for item in trash)
    return {
        "version": layout.get("version", 1),
        "generated_at": layout.get("generated_at"),
        "settings": layout.get("settings", {}),
        "nodes": _localized_category_nodes(layout.get("nodes", []), items),
        "clusters": clusters,
        "trash": trash,
        "object_count": len(items),
        "assigned_count": len(assigned_ids),
        "cluster_count": len(clusters),
        "trash_count": len(trash),
        "attribute_options": _review_attribute_options(),
        "path_ids": _published_paths(layout),
        **_dedup_undo_info(),
    }


def _published_paths(layout):
    return path_view(layout, read_json(LIBRARY_DIR.parent / REGISTRY_NAME) or {})


@app.get('/api/dedup-tree/paths')
def dedup_tree_paths():
    with DEDUP_LOCK:
        return _published_paths(load_dedup_tree_layout())


def _ensure_dedup_tree_layout() -> dict:
    from stage4_dedup import items_fingerprint

    items_by_id = _dedup_tree_items()
    previous = load_dedup_tree_layout() if DEDUP_TREE_PATH.is_file() else None
    preview_ids = set(previous.get("preview_instance_ids", [])) if previous else set()
    items = [
        item for instance_id, item in items_by_id.items()
        if not preview_ids or instance_id in preview_ids
    ]
    current_fingerprint = items_fingerprint(items)
    if previous is not None and previous.get("source_fingerprint") == current_fingerprint:
        return previous
    if previous is not None:
        raise HTTPException(
            status_code=409,
            detail="类别树已过期，请点击“补全属性并生成树”重新生成属性物体组和类别树",
        )
    layout = generate_dedup_tree_layout(items)
    _rebuild_library_serialized(layout)
    save_dedup_tree_layout(layout)
    return layout


@app.get("/api/dedup-tree/context/{instance_id}")
def dedup_tree_context_image(instance_id: str):
    from stage3_attribute import build_highlighted_scene_context, find_instances

    instance = next(
        (item for item in find_instances("sam3") if item["instance_id"] == instance_id),
        None,
    )
    if instance is None:
        raise HTTPException(status_code=404, detail="找不到物体的跟踪记录")
    image = build_highlighted_scene_context(instance, full_frame=True)
    if image is None:
        raise HTTPException(status_code=404, detail="这个物体没有可用的原始场景背景")
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)
    return Response(
        content=output.getvalue(), media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@lru_cache(maxsize=2)
def _preview_items(version):
    return _dedup_tree_items()


@lru_cache(maxsize=256)
def _context_thumbnail(context, mask, context_stamp, mask_stamp, scene=None, bbox=None, scene_stamp=None):
    with Image.open(context) as source:
        rgb = source.convert('RGB')
    with Image.open(mask) as source:
        selection = source.convert('L')
    if rgb.size != selection.size:
        raise ValueError('背景与掩码尺寸不一致')
    if scene and bbox:
        with Image.open(scene) as source:
            frame=source.convert('RGB')
        x,y,x2,y2=bbox
        if rgb.size!=(x2-x,y2-y) or not (0<=x<x2<=frame.width and 0<=y<y2<=frame.height):
            raise ValueError('背景坐标不匹配')
        bounds=selection.point(lambda p:255 if p>127 else 0).getbbox()
        if bounds:
            a,b,c,d=bounds
            px=max(4,round((c-a)*.10));py=max(4,round((d-b)*.10))
            crop=(max(0,x+a-px),max(0,y+b-py),min(frame.width,x+c+px),min(frame.height,y+d+py))
            expanded=Image.new('L',frame.size)
            expanded.paste(selection,(x,y))
            rgb=frame.crop(crop);selection=expanded.crop(crop)
    rgb.thumbnail((384,384))
    selection = selection.resize(rgb.size, Image.Resampling.NEAREST)
    pixels = np.asarray(rgb)
    result = (pixels.astype(np.float32)*0.40).astype(np.uint8)
    keep = np.asarray(selection)>127
    result[keep] = pixels[keep]
    output = BytesIO()
    Image.fromarray(result).save(output,format='JPEG',quality=90)
    return output.getvalue()


@app.get('/api/dedup-tree/preview/{instance_id}')
def dedup_tree_preview(instance_id: str):
    cache = BASE_DIR/'objects/new_library_work/attributes.jsonl'
    item = _preview_items(cache.stat().st_mtime_ns).get(instance_id)
    if item is None:
        raise HTTPException(status_code=404,detail='找不到物体')
    try:
        context = resolve_project_path(item['context_path'])
        mask = resolve_project_path(item['context_mask_path'])
        scene=resolve_project_path(item['scene_frame_path']) if item.get('scene_frame_path') else None
        bbox=tuple(item['context_bbox']) if item.get('context_bbox') else None
        content = _context_thumbnail(str(context),str(mask),context.stat().st_mtime_ns,mask.stat().st_mtime_ns,
                                     str(scene) if scene else None,bbox,scene.stat().st_mtime_ns if scene else None)
        return Response(content=content,media_type='image/jpeg',headers={'Cache-Control':'no-cache'})
    except (KeyError,OSError,ValueError):
        return FileResponse(resolve_project_path(item['best_quality_path']))


@app.get("/api/dedup-tree")
def dedup_tree_data():
    with DEDUP_LOCK:
        return _dedup_tree_payload(_ensure_dedup_tree_layout())


def _manual_tree_name(value: str) -> str:
    name = " ".join(value.split())
    if not name:
        raise HTTPException(status_code=400, detail="名称不能为空")
    return name


@app.post("/api/dedup-tree/nodes")
@atomic_tree_edit
def create_dedup_tree_node(request: DedupTreeCreateNode):
    _assert_no_model_job()
    name = _manual_tree_name(request.name)
    with DEDUP_LOCK:
        layout = deepcopy(_ensure_dedup_tree_layout())
        if request.parent_id not in {node["id"] for node in layout.get("nodes", [])}:
            raise HTTPException(status_code=404, detail="找不到父节点")
        node_id = f"open.manual.{uuid.uuid4().hex[:16]}"
        layout["nodes"].append({
            "id": node_id,
            "label": name,
            "label_zh": name,
            "definition": "manually created category",
            "definition_zh": "人工创建的物体类别",
            "parent_id": request.parent_id,
        })
        _record_dedup_undo(load_dedup_tree_layout(), f"新建节点：{name}")
        save_dedup_tree_layout(layout)
        return {"ok": True, "node_id": node_id, **_tree_edit_response(layout,request.compact)}


@app.post("/api/dedup-tree/nodes/rename")
@atomic_tree_edit
def rename_dedup_tree_node(request: DedupTreeRenameNode):
    _assert_no_model_job()
    name = _manual_tree_name(request.name)
    with DEDUP_LOCK:
        layout = deepcopy(_ensure_dedup_tree_layout())
        node = next(
            (item for item in layout.get("nodes", []) if item["id"] == request.node_id),
            None,
        )
        if node is None:
            raise HTTPException(status_code=404, detail="找不到类别节点")
        node["label"] = name
        node["label_zh"] = name
        node["display_label_zh"] = name
        node["manual_name"] = True
        _record_dedup_undo(load_dedup_tree_layout(), f"修改节点名称：{name}")
        save_dedup_tree_layout(layout)
        revision = _schedule_library_sync(layout)
        return {
            "ok": True, "library_sync_revision": revision,
            **_tree_edit_response(layout,request.compact),
        }


@app.post("/api/dedup-tree/nodes/delete")
@atomic_tree_edit
def delete_dedup_tree_node(request: DedupTreeDeleteNode):
    """Delete one category while safely lifting all contents to its parent."""
    _assert_no_model_job()
    with DEDUP_LOCK:
        layout = deepcopy(_ensure_dedup_tree_layout())
        node = next(
            (item for item in layout.get("nodes", []) if item["id"] == request.node_id),
            None,
        )
        if node is None:
            raise HTTPException(status_code=404, detail="找不到类别节点")
        parent_id = node.get("parent_id")
        if not parent_id:
            raise HTTPException(status_code=400, detail="根节点不能删除")
        moved_children = 0
        for child in layout.get("nodes", []):
            if child.get("parent_id") == request.node_id:
                child["parent_id"] = parent_id
                moved_children += 1
        moved_clusters = 0
        for cluster in layout.get("clusters", []):
            if cluster.get("node_id") == request.node_id:
                cluster["node_id"] = parent_id
                moved_clusters += 1
        layout["nodes"] = [
            item for item in layout.get("nodes", []) if item["id"] != request.node_id
        ]
        _record_dedup_undo(
            load_dedup_tree_layout(),
            f"删除节点：{node.get('label_zh') or node.get('label')}",
        )
        save_dedup_tree_layout(layout)
        revision = _schedule_library_sync(layout)
        return {
            "ok": True,
            "parent_id": parent_id,
            "moved_children": moved_children,
            "moved_clusters": moved_clusters,
            "library_sync_revision": revision,
            **_tree_edit_response(layout,request.compact),
        }


@app.post("/api/dedup-tree/clusters/rename")
@atomic_tree_edit
def rename_dedup_tree_cluster(request: DedupTreeRenameCluster):
    _assert_no_model_job()
    name = _manual_tree_name(request.name)
    with DEDUP_LOCK:
        layout = deepcopy(_ensure_dedup_tree_layout())
        cluster = next(
            (item for item in layout.get("clusters", []) if item["id"] == request.cluster_id),
            None,
        )
        if cluster is None:
            raise HTTPException(status_code=404, detail="找不到物体组")
        cluster["display_name"] = name
        _record_dedup_undo(load_dedup_tree_layout(), f"修改物体组名称：{name}")
        save_dedup_tree_layout(layout)
        revision = _schedule_library_sync(layout)
        return {
            "ok": True, "library_sync_revision": revision,
            **_tree_edit_response(layout,request.compact),
        }


@app.post('/api/dedup-tree/clusters')
@atomic_tree_edit
def create_dedup_tree_cluster(request: DedupTreeCreateCluster):
    _assert_no_model_job()
    name=_manual_tree_name(request.name)
    with DEDUP_LOCK:
        layout=deepcopy(_ensure_dedup_tree_layout())
        if request.node_id not in {n['id'] for n in layout['nodes']}:
            raise HTTPException(status_code=404,detail='当前类别不存在，请刷新后重试')
        cluster={'id':'cluster_manual_'+uuid.uuid4().hex[:12],'node_id':request.node_id,
                 'member_ids':[],'display_name':name,'origin':'manual','keep_empty':True}
        previous_tree=DEDUP_TREE_PATH.read_bytes() if DEDUP_TREE_PATH.is_file() else None
        undo_before=set(_dedup_undo_snapshots())
        _record_dedup_undo(load_dedup_tree_layout(),f'新建物体簇：{name}')
        layout['clusters'].append(cluster)
        try:
            save_dedup_tree_layout(layout)
        except Exception:
            _restore_file(DEDUP_TREE_PATH,previous_tree)
            for snapshot in set(_dedup_undo_snapshots())-undo_before:snapshot.unlink(missing_ok=True)
            raise
        return {'ok':True,'cluster_id':cluster['id'],**_tree_edit_response(layout,request.compact)}


def _object_edit_fields(item):
    return {k:deepcopy(item.get(k,{} if k in ('attributes','attributes_zh','attribute_paths') else None))
            for k in ('attributes','attributes_zh','attribute_paths','display_name_zh','category_path','wordnet_warning','category_review')}


def _tree_edit_response(layout, compact=False, updated_items=None):
    if not compact:return {'tree':_dedup_tree_payload(layout)}
    # Reuse unchanged UI records, sending fields only for edited objects.
    return {'tree_patch':{k:deepcopy(layout[k]) for k in ('nodes','clusters','trash_instance_ids') if k in layout}
            | {'cluster_count':len(layout.get('clusters',[])),**_dedup_undo_info(),
               'path_ids':_published_paths(layout),
               'object_updates':{i:_object_edit_fields(item) for i,item in (updated_items or {}).items()}}}


@app.post('/api/dedup-tree/clusters/{cluster_id}/root')
@atomic_tree_edit
def move_dedup_tree_cluster_to_root(cluster_id: str, request: DedupTreeClusterAction):
    return _structural_cluster_action(cluster_id,'root',request.compact)


@app.post('/api/dedup-tree/clusters/{cluster_id}/move')
@atomic_tree_edit
def move_dedup_tree_cluster(cluster_id: str, request: DedupTreeClusterMove):
    return _structural_cluster_action(cluster_id, 'move', request.compact, request.node_id)


@app.post('/api/dedup-tree/clusters/{cluster_id}/delete')
@atomic_tree_edit
def delete_dedup_tree_cluster(cluster_id: str, request: DedupTreeClusterAction):
    return _structural_cluster_action(cluster_id,'delete',request.compact)


def _structural_cluster_action(cluster_id,action,compact,node_id=None):
    _assert_no_model_job()
    with DEDUP_LOCK:
        original=deepcopy(_ensure_dedup_tree_layout());layout=deepcopy(original)
        cluster=next((c for c in layout['clusters'] if c['id']==cluster_id),None)
        if cluster is None:raise HTTPException(status_code=404,detail='物体簇不存在，请刷新后重试')
        if action in ('root', 'move'):
            if action == 'root':
                target = next((n for n in layout['nodes'] if n.get('parent_id') is None), None)
                if target is None:
                    raise HTTPException(status_code=409, detail='分类树缺少根节点')
            else:
                target = next((n for n in layout['nodes'] if n['id'] == node_id), None)
                if target is None:
                    raise HTTPException(status_code=404, detail='找不到目标类别')
            if cluster['node_id'] == target['id']:
                return {'ok':True,'unchanged':True,**_tree_edit_response(layout,compact)}
            cluster['node_id'] = target['id']
            target_name = '根节点' if action == 'root' else target.get('label_zh') or target.get('label', node_id)
            label = f'整簇移到{target_name}：{len(cluster["member_ids"])}个物体'
        else:
            layout['clusters']=[c for c in layout['clusters'] if c['id']!=cluster_id]
            # Delete the grouping, never its objects. Dissolve nonempty groups in place.
            for member in cluster['member_ids']:
                layout['clusters'].append({'id':'cluster_manual_'+uuid.uuid4().hex[:12],
                    'node_id':cluster['node_id'],'member_ids':[member],'origin':'manual'})
            label=f'删除物体簇：{cluster.get("display_name") or "物体组"}'
        old=DEDUP_TREE_PATH.read_bytes() if DEDUP_TREE_PATH.is_file() else None
        undo_before=set(_dedup_undo_snapshots());_record_dedup_undo(original,label)
        try:save_dedup_tree_layout(layout)
        except Exception:
            _restore_file(DEDUP_TREE_PATH,old)
            for p in set(_dedup_undo_snapshots())-undo_before:p.unlink(missing_ok=True)
            raise
        revision=_schedule_library_sync(layout)
        return {'ok':True,'library_sync_revision':revision,**_tree_edit_response(layout,compact)}


@app.post("/api/dedup-tree/move")
@atomic_tree_edit
def move_dedup_tree_object(request: DedupTreeMove):
    _assert_no_model_job()
    if bool(request.target_cluster_id) == bool(request.target_node_id):
        raise HTTPException(status_code=400, detail="必须选择目标簇或目标节点之一")
    with DEDUP_LOCK:
        layout = deepcopy(_ensure_dedup_tree_layout())
        known_ids = {
            value for cluster in layout.get("clusters", [])
            for value in cluster.get("member_ids", [])
        } | set(layout.get("trash_instance_ids", []))
        if request.instance_id not in known_ids:
            raise HTTPException(status_code=404, detail="树中没有这个物体")
        try:
            move_dedup_tree_instance(
                layout, request.instance_id, request.target_cluster_id,
                request.target_node_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        _record_dedup_undo(load_dedup_tree_layout(), "移动物体")
        save_dedup_tree_layout(layout)
        revision = _schedule_library_sync(layout)
        destination = next(
            cluster for cluster in layout["clusters"]
            if request.instance_id in cluster.get("member_ids", [])
        )
        return {
            "ok": True,
            "cluster_id": destination["id"],
            "node_id": destination["node_id"],
            "library_sync_revision": revision,
        }


@app.post("/api/dedup-tree/trash")
@atomic_tree_edit
def trash_dedup_tree_object(request: DedupTreeTrash):
    result=_hard_delete_objects([request.instance_id])
    result['deleted_id']=request.instance_id
    return result


@app.post('/api/dedup-tree/trash-many')
@atomic_tree_edit
def trash_many_dedup_tree_objects(request: DedupTreeTrashMany):
    return _hard_delete_objects(request.instance_ids)


def _hard_delete_objects(instance_ids):
    _assert_no_model_job()
    with DEDUP_LOCK:
        ids=set(instance_ids);layout=deepcopy(_ensure_dedup_tree_layout())
        items=_dedup_tree_items()
        if not ids<=items.keys():raise HTTPException(status_code=404,detail='部分物体记录不存在，请刷新后重试')
        selected=[items[i] for i in sorted(ids)]
        directories=set();manifests={}
        for item in selected:
            directory=resolve_project_path(item['best_quality_path']).parent
            if not directory.is_relative_to(TRACKS_DIR.resolve()) or not directory.name.startswith('object_'):
                raise HTTPException(status_code=409,detail='物体资产目录不符合安全删除范围，未删除')
            for other_id,other in items.items():
                if other_id not in ids and resolve_project_path(other['best_quality_path']).parent==directory:
                    raise HTTPException(status_code=409,detail='资产目录被其他物体共享，未删除')
            directories.add(directory)
            manifest=resolve_project_path(item.get('track_manifest',directory.parent/'manifest.json'))
            review=directory.parent.parent/'initial_sam3_sr_2k'/'manifest.json'
            for path in (manifest,review):
                if path.is_file():
                    if not path.resolve().is_relative_to(TRACKS_DIR.resolve()):
                        raise HTTPException(status_code=409,detail='物体清单不在跟踪目录内，未删除')
                    manifests.setdefault(path,set()).add(int(item['object_id']))
        tx=_EDIT_TRANSACTION.get()
        _record_dedup_undo(layout,f'直接删除{len(ids)}个物体（可撤销10步）')
        import stage4_dedup as stage
        rows=read_json(stage.ATTR_CACHE,'jsonl') or []
        tx.write_json(stage.ATTR_CACHE,[r for r in rows if r.get('instance_id') not in ids],'jsonl')
        overrides=read_json(ATTRIBUTE_OVERRIDES) or {}
        for i in ids:overrides.pop(i,None)
        tx.write_json(ATTRIBUTE_OVERRIDES,overrides)
        for cluster in layout['clusters']:cluster['member_ids']=[i for i in cluster['member_ids'] if i not in ids]
        layout['clusters']=[c for c in layout['clusters'] if c['member_ids'] or c.get('keep_empty')]
        layout['trash_instance_ids']=[i for i in layout.get('trash_instance_ids',[]) if i not in ids]
        for i in ids:layout.get('instance_fingerprints',{}).pop(i,None)
        if 'preview_instance_ids' in layout:layout['preview_instance_ids']=[i for i in layout['preview_instance_ids'] if i not in ids]
        for manifest,removed in manifests.items():
            data=read_json(manifest)
            data['objects']=[v for v in data.get('objects',[]) if int(v.get('object_id',-1)) not in removed]
            tx.write_json(manifest,data)
        from incremental_library import sync_tree
        remaining=[i for key,i in items.items() if key not in ids]
        from stage4_dedup import items_fingerprint
        layout['source_fingerprint']=items_fingerprint(remaining)
        with LIBRARY_BUILD_LOCK:
            sync_tree(layout,remaining,LIBRARY_DIR,stage.ID_REGISTRY_PATH,transaction=tx)
            for directory in sorted(directories):tx.remove(directory)
        save_dedup_tree_layout(layout)
        revision=_schedule_library_sync(layout)
        return {'ok':True,'deleted_ids':sorted(ids),'object_count':len(remaining),
                'library_sync_revision':revision}


@app.post("/api/dedup-tree/objects/{instance_id}")
@atomic_tree_edit
def update_dedup_tree_object(instance_id: str, request: DedupTreeObjectUpdate):
    """Save one mask's name and attributes without changing its manual grouping."""
    _assert_no_model_job()
    name = _manual_tree_name(request.name)
    options = _review_attribute_options()
    expected_keys = set(options)
    if set(request.attributes) != expected_keys:
        raise HTTPException(status_code=400, detail="必须完整选择五项物体属性")
    labels_by_key = {
        key: {choice["value"]: choice["label"] for choice in choices}
        for key, choices in options.items()
    }
    for key, value in request.attributes.items():
        if value not in labels_by_key[key]:
            raise HTTPException(status_code=400, detail=f"{key} 不是允许的属性选项")

    with DEDUP_LOCK:
        layout = deepcopy(_ensure_dedup_tree_layout())
        source_cluster = next(
            (
                cluster for cluster in layout.get("clusters", [])
                if instance_id in cluster.get("member_ids", [])
            ),
            None,
        )
        in_trash = instance_id in layout.get("trash_instance_ids", [])
        if source_cluster is None and not in_trash:
            raise HTTPException(status_code=404, detail="树中没有这个掩码物体")

        try:
            overrides = (
                json.loads(ATTRIBUTE_OVERRIDES.read_text())
                if ATTRIBUTE_OVERRIDES.is_file() else {}
            )
        except json.JSONDecodeError:
            overrides = {}
        existing = overrides.get(instance_id, {})
        if not isinstance(existing, dict):
            existing = {}
        old_attributes = existing.get("attributes")
        if not isinstance(old_attributes, dict):
            old_attributes = {
                key: value for key, value in existing.items()
                if key in {"category", *expected_keys}
            }
        old_attributes_zh = existing.get("attributes_zh")
        if not isinstance(old_attributes_zh, dict):
            old_attributes_zh = {}
        overrides[instance_id] = {
            **existing,
            "display_name_zh": name,
            "attributes": {**old_attributes, **request.attributes},
            "attributes_zh": {
                **old_attributes_zh,
                **{
                    key: labels_by_key[key][value]
                    for key, value in request.attributes.items()
                },
            },
        }

        _record_dedup_undo(
            load_dedup_tree_layout(), f"修改掩码名称和属性：{name}"
        )
        previous_overrides = (
            ATTRIBUTE_OVERRIDES.read_bytes() if ATTRIBUTE_OVERRIDES.is_file() else None
        )
        try:
            _write_json_atomic(ATTRIBUTE_OVERRIDES, overrides)
            items = _dedup_tree_items()
            edited = items.get(instance_id)
            if edited is None:
                raise HTTPException(status_code=404, detail="属性缓存中没有这个掩码物体")

            # A property edit is not a regrouping operation. Preserve all cluster
            # IDs, labels and members even when another cluster has equal values.

            from stage4_dedup import items_fingerprint
            layout["source_fingerprint"] = items_fingerprint(list(items.values()))
            layout["generated_at"] = datetime.now(timezone.utc).isoformat()
            save_dedup_tree_layout(layout)
        except Exception:
            _restore_file(ATTRIBUTE_OVERRIDES, previous_overrides)
            raise
        revision = _schedule_library_sync(layout)
        return {
            "ok": True,
            "library_sync_revision": revision,
            **_tree_edit_response(layout,request.compact,{instance_id:items[instance_id]}),
        }


@app.post('/api/dedup-tree/clusters/{cluster_id}/attributes')
@atomic_tree_edit
def update_dedup_tree_cluster_attributes(cluster_id: str, request: DedupTreeClusterAttributes):
    """Apply a controlled attribute signature to every current member atomically."""
    _assert_no_model_job()
    name=_manual_tree_name(request.name) if request.name is not None else None
    options=_review_attribute_options()
    labels={key:{c['value']:c['label'] for c in choices} for key,choices in options.items()}
    if set(request.attributes)!=set(labels):
        raise HTTPException(status_code=400,detail='必须完整选择五项物体属性')
    if any(value not in labels[key] for key,value in request.attributes.items()):
        raise HTTPException(status_code=400,detail='属性必须使用给定选项')
    with DEDUP_LOCK:
        original=deepcopy(_ensure_dedup_tree_layout())
        layout=deepcopy(original)
        cluster=next((c for c in layout['clusters'] if c['id']==cluster_id),None)
        if not cluster or not cluster.get('member_ids'):
            raise HTTPException(status_code=404,detail='物体簇不存在或已发生变化，请刷新后重试')
        members=set(cluster['member_ids'])
        existing_items=_dedup_tree_items()
        if not members<=existing_items.keys():
            raise HTTPException(status_code=409,detail='簇成员缺少属性记录，请刷新后重试')
        previous=ATTRIBUTE_OVERRIDES.read_bytes() if ATTRIBUTE_OVERRIDES.is_file() else None
        previous_tree=DEDUP_TREE_PATH.read_bytes() if DEDUP_TREE_PATH.is_file() else None
        overrides=json.loads(previous) if previous is not None else {}
        for member in members:
            value=deepcopy(overrides.get(member,{}))
            attrs=value.get('attributes')
            if not isinstance(attrs,dict):attrs={k:v for k,v in value.items() if k in {'category',*labels}}
            value['attributes']={**attrs,**request.attributes}
            value['attributes_zh']={**value.get('attributes_zh',{}),**{k:labels[k][v] for k,v in request.attributes.items()}}
            overrides[member]=value
        undo_before=set(_dedup_undo_snapshots())
        _record_dedup_undo(original,f'修改整簇名称和属性：{len(members)}个物体' if name else f'修改整簇属性：{len(members)}个物体')
        try:
            if name is not None:
                cluster['display_name']=name
                for member in cluster['member_ids']:
                    overrides.setdefault(member,{})['display_name_zh']=name
            _write_json_atomic(ATTRIBUTE_OVERRIDES,overrides)
            items=_dedup_tree_items()
            cluster['origin']='human_cluster_attribute_edit'
            from stage4_dedup import items_fingerprint
            layout['source_fingerprint']=items_fingerprint(list(items.values()))
            layout['generated_at']=datetime.now(timezone.utc).isoformat()
            save_dedup_tree_layout(layout)
        except Exception:
            _restore_file(ATTRIBUTE_OVERRIDES,previous)
            _restore_file(DEDUP_TREE_PATH,previous_tree)
            for snapshot in set(_dedup_undo_snapshots())-undo_before:snapshot.unlink(missing_ok=True)
            raise
        revision=_schedule_library_sync(layout)
        return {'ok':True,'updated_count':len(members),'merged_clusters':0,
                'library_sync_revision':revision,
                **_tree_edit_response(layout,request.compact,{i:items[i] for i in cluster['member_ids']})}


@app.get("/api/dedup-tree/library-sync")
def dedup_tree_library_sync_status():
    with LIBRARY_SYNC_LOCK:
        revision = int(LIBRARY_SYNC_STATE["revision"])
        completed = int(LIBRARY_SYNC_STATE["completed_revision"])
        running = bool(LIBRARY_SYNC_STATE["running"])
        error = LIBRARY_SYNC_STATE["error"]
    return {
        "pending": LIBRARY_SYNC_MARKER.is_file() or running or completed < revision,
        "running": running,
        "revision": revision,
        "completed_revision": completed,
        "error": error,
    }


@app.post("/api/dedup-tree/undo")
@atomic_tree_edit
def undo_dedup_tree_edit(request: DedupTreeUndoRequest | None = None):
    """Restore the state before the latest human tree edit."""
    _assert_no_model_job()
    with DEDUP_LOCK, LIBRARY_BUILD_LOCK:
        records=_dedup_undo_snapshots()
        if records:
            record=read_record(records[-1])
            if record.get('version')==2:
                before_overrides=read_json(ATTRIBUTE_OVERRIDES) or {}
                # Accept early v2 records too: derived indexes can have newer
                # timestamps after subsequent edits have themselves been undone.
                import stage4_dedup as stage
                authoritative={**record,'changes':[c for c in record['changes']
                    if not Path(c['path']).is_relative_to(LIBRARY_DIR.resolve())
                    and Path(c['path'])!=stage.ID_REGISTRY_PATH.resolve()]}
                tx=_EDIT_TRANSACTION.get();tx.undo(authoritative)
                tx.state['cleanup'].append(str(records[-1]));tx.flush()
                layout=read_json(DEDUP_TREE_PATH)
                if record.get('moves'):
                    from incremental_library import sync_tree
                    sync_tree(layout,list(_dedup_tree_items().values()),LIBRARY_DIR,stage.ID_REGISTRY_PATH,transaction=tx)
                restored=read_json(ATTRIBUTE_OVERRIDES) or {}
                changed={i for i in set(before_overrides)|set(restored) if before_overrides.get(i)!=restored.get(i)}
                compact=bool(request and request.compact and not record.get('moves'))
                items=_dedup_tree_items() if compact and changed else {}
                revision=_schedule_library_sync(layout)
                result={'ok':True,'undone_action':record['action'],'library_sync_revision':revision,
                        **_tree_edit_response(layout,compact,{i:items[i] for i in changed if i in items})}
                # This record is consumed only after the transaction commits.
                previous=records[:-1]
                info={'can_undo':bool(previous),'undo_action':read_record(previous[-1])['action'] if previous else ''}
                result.get('tree_patch',result.get('tree',{})).update(info)
                return result
        snapshot, layout, action, stored_overrides = _load_latest_dedup_undo()
        current_overrides=json.loads(ATTRIBUTE_OVERRIDES.read_text()) if ATTRIBUTE_OVERRIDES.is_file() else {}
        compact=bool(request and request.compact)
        changed_ids={i for i in set(current_overrides)|set(stored_overrides or {})
                     if current_overrides.get(i)!=(stored_overrides or {}).get(i)} if stored_overrides is not None else set()
        if stored_overrides is not None:
            _write_json_atomic(ATTRIBUTE_OVERRIDES, stored_overrides)
        save_dedup_tree_layout(layout)
        snapshot.unlink(missing_ok=True)
        revision = _schedule_library_sync(layout)
        items=_dedup_tree_items() if compact and changed_ids else {}
        return {
            "ok": True,
            "undone_action": action,
            "library_sync_revision": revision,
            **_tree_edit_response(layout,compact,{i:items[i] for i in changed_ids if i in items}),
        }


@app.post("/api/dedup-tree/regenerate")
@atomic_tree_edit
def regenerate_dedup_tree(request: DedupTreeRegenerate):
    _assert_no_model_job()
    with DEDUP_LOCK:
        items = list(_dedup_tree_items().values())
        previous = load_dedup_tree_layout() if DEDUP_TREE_PATH.is_file() else None
        if previous is not None:
            previous, _ = backfill_layout_instance_fingerprints(previous, items)
        layout = generate_dedup_tree_layout(
            items,
            request.clip_threshold,
            request.attribute_threshold,
        )
        if previous is not None:
            layout = inherit_unchanged_adjustments(previous, layout)
        if previous is not None:
            _record_dedup_undo(previous, "重新自动生成树")
        save_dedup_tree_layout(layout, archive_existing=True)
        revision = _schedule_library_sync(layout)
        return {"ok": True, "tree": _dedup_tree_payload(layout), "library_sync_revision": revision}


@app.get("/api/dedup")
def dedup_data():
    if not DEDUP_CANDIDATES.is_file() or not (WORK_DIR / "instances.json").is_file():
        raise HTTPException(status_code=404, detail="请先运行 stage4_dedup.py")
    candidate_data = json.loads(DEDUP_CANDIDATES.read_text())
    instances = {
        item["instance_id"]: item
        for item in json.loads((WORK_DIR / "instances.json").read_text())
    }
    pairs = []
    for candidate in candidate_data.get("candidates", []):
        left = instances[candidate["left_instance_id"]]
        right = instances[candidate["right_instance_id"]]
        pairs.append({
            **candidate,
            "left": {
                "instance_id": left["instance_id"],
                "object_id": left["object_id"],
                "session_key": left["session_key"],
                "quality_score": left.get("representative_quality_score", 0.0),
                "attributes": left["attributes"],
                "best_url": _track_image_url(left["best_quality_path"]),
            },
            "right": {
                "instance_id": right["instance_id"],
                "object_id": right["object_id"],
                "session_key": right["session_key"],
                "quality_score": right.get("representative_quality_score", 0.0),
                "attributes": right["attributes"],
                "best_url": _track_image_url(right["best_quality_path"]),
            },
        })
    clusters = _build_dedup_clusters(pairs)
    return {
        "clip_recall_threshold": candidate_data.get("clip_recall_threshold", 0.88),
        "attribute_threshold": candidate_data.get("attribute_threshold", 0.50),
        "pairs": pairs,
        "pending": sum(item["decision"] == "pending" for item in pairs),
        "automatic": sum(item["decision"] == "auto_merge" for item in pairs),
        "clusters": clusters,
        "pending_clusters": sum(item["status"] == "pending" for item in clusters),
    }


def _build_dedup_clusters(pairs: list[dict]) -> list[dict]:
    """Build conservative complete-link clusters from pairwise candidates."""
    eligible = {"pending", "auto_merge", "merge"}
    objects = {}
    active_by_key = {}
    for pair in pairs:
        left_id, right_id = pair["left_instance_id"], pair["right_instance_id"]
        objects[left_id], objects[right_id] = pair["left"], pair["right"]
        if pair["decision"] in eligible:
            active_by_key[frozenset((left_id, right_id))] = pair

    parent = {instance_id: instance_id for instance_id in objects}

    def find(instance_id):
        while parent[instance_id] != instance_id:
            parent[instance_id] = parent[parent[instance_id]]
            instance_id = parent[instance_id]
        return instance_id

    def groups():
        result = {}
        for instance_id in parent:
            result.setdefault(find(instance_id), set()).add(instance_id)
        return result

    def union(left_id, right_id):
        left_root, right_root = find(left_id), find(right_id)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    # Preserve relations that are already accepted by automatic or manual review.
    for pair in pairs:
        if pair["decision"] in {"auto_merge", "merge"}:
            union(pair["left_instance_id"], pair["right_instance_id"])

    # Add pending relations from strongest to weakest, but only when every member
    # across the two groups has an eligible edge. This prevents chain explosions.
    pending_pairs = sorted(
        (pair for pair in pairs if pair["decision"] == "pending"),
        key=lambda pair: (
            float((pair.get("vlm_verification") or {}).get(
                "same_type_confidence", 0.0
            )),
            pair["visual_similarity"],
        ),
        reverse=True,
    )
    for pair in pending_pairs:
        left_id, right_id = pair["left_instance_id"], pair["right_instance_id"]
        current_groups = groups()
        left_group, right_group = current_groups[find(left_id)], current_groups[find(right_id)]
        if left_group == right_group:
            continue
        if all(
            frozenset((left_member, right_member)) in active_by_key
            for left_member in left_group
            for right_member in right_group
        ):
            union(left_id, right_id)

    clusters = []
    for member_set in groups().values():
        active_members = {
            instance_id for instance_id in member_set
            if any(instance_id in key for key in active_by_key)
        }
        if len(active_members) < 2:
            continue
        member_ids = sorted(active_members)
        member_set = set(member_ids)
        edges = [
            pair for pair in pairs
            if pair["left_instance_id"] in member_set
            and pair["right_instance_id"] in member_set
        ]
        active_edges = [pair for pair in edges if pair["decision"] in eligible]
        status = (
            "pending" if any(pair["decision"] == "pending" for pair in active_edges)
            else "manual_merge" if any(pair["decision"] == "merge" for pair in active_edges)
            else "auto_merge"
        )
        clusters.append({
            "cluster_id": uuid.uuid5(
                uuid.NAMESPACE_URL, "robocoin-dedup:" + "|".join(member_ids)
            ).hex[:16],
            "status": status,
            "members": [objects[instance_id] for instance_id in member_ids],
            "member_ids": member_ids,
            "edge_count": len(active_edges),
            "candidate_edge_count": len(edges),
            "pending_edge_count": sum(
                pair["decision"] == "pending" for pair in active_edges
            ),
            "manual_edge_count": sum(
                pair["decision"] in {"merge", "reject"} for pair in edges
            ),
            "auto_edge_count": sum(
                pair["decision"] == "auto_merge" for pair in active_edges
            ),
            "max_visual_similarity": max(
                (pair["visual_similarity"] for pair in active_edges), default=0.0
            ),
            "max_vlm_confidence": max(
                (float((pair.get("vlm_verification") or {}).get(
                    "same_type_confidence", 0.0
                )) for pair in active_edges), default=0.0
            ),
        })
    clusters.sort(key=lambda item: (
        item["status"] != "pending", -len(item["members"]), item["cluster_id"]
    ))
    return clusters


@app.post("/api/dedup/settings")
def update_dedup_settings(request: DedupSettings):
    _assert_no_model_job()
    with DEDUP_LOCK:
        output = _run_library_build(request.dict())
    return {"ok": True, "build_output": output}


@app.post("/api/pipeline/vlm/job")
def start_vlm_pipeline_job(request: VlmRunRequest):
    """Start the full library pipeline without a fixed wall-clock timeout."""
    if request.tree_action and (request.force or request.limit):
        raise HTTPException(status_code=400, detail="单独类别去重或撤销不能同时重新标注或限定样本")
    with LIBRARY_SYNC_LOCK:
        if LIBRARY_SYNC_STATE["running"] or LIBRARY_SYNC_STATE.get("thread") is not None:
            raise HTTPException(status_code=409, detail="物体库正在同步，请同步完成后再运行类别去重")
    with JOB_LOCK:
        for job in JOBS.values():
            if _job_is_running(job):
                raise HTTPException(status_code=409, detail="已有模型任务正在运行")
        _unload_resident_sam3()
        job_id = uuid.uuid4().hex
        log_dir = WORK_DIR / ".jobs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"vlm-library-{job_id}.log"
        command = [sys.executable, str(BASE_DIR / "whole_tree_category_dedup.py")] if request.tree_action else [
            sys.executable, str(BASE_DIR / "run_vlm_library_pipeline.py"), "--tracker", request.tracker]
        if request.tree_action == "undo":
            command.append("--undo")
        if request.tree_action == "chinese":
            command = [sys.executable, str(BASE_DIR / "reclassify_chinese.py")]
        if request.tree_action == "simplify":
            command = [sys.executable, str(BASE_DIR / "simplify_current_taxonomy.py")]
        if request.tree_action == "update":
            command = [sys.executable, str(BASE_DIR / "update_current_taxonomy.py")]
        if request.tree_action == "identity":
            command = [sys.executable, str(BASE_DIR / "rerun_identity_only.py")]
        if request.tree_action == "identity_classify":
            command = [sys.executable, str(BASE_DIR / "rerun_identity_classify.py")]
        if request.tree_action == "prune":
            command = [sys.executable, str(BASE_DIR / "prune_fixed_taxonomy.py")]
        if request.tree_action == 'full':
            command = [sys.executable,str(BASE_DIR/'run_vlm_library_pipeline.py'),'--tracker',request.tracker,'--classify-existing']
        if request.tree_action in ("fixed", "chinese", "simplify", "update"):
            command = [sys.executable, str(BASE_DIR / "classify_fixed_tree.py")]
        if request.tree_action == "recover_attributes":
            command = [sys.executable, str(BASE_DIR / "recover_saved_attributes.py")]
        if request.tree_action == "texture":
            command = [sys.executable, str(BASE_DIR / "migrate_texture.py")]
        if request.force:
            command.append("--force")
        if request.limit:
            command.extend(["--limit", str(request.limit)])
        environment = os.environ.copy()
        environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        with log_path.open("w") as log_file:
            process = subprocess.Popen(
                command,
                cwd=BASE_DIR,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        JOBS[job_id] = {
            "process": process,
            "log_path": log_path,
            "kind": "vlm_library_pipeline",
            "session": "all",
            "cancel_requested": False,
        }
    return {"job_id": job_id, "kind": "vlm_library_pipeline"}


@app.get("/api/pipeline/vlm/job/active")
def active_vlm_pipeline_job():
    """Let a refreshed or newly opened page resume progress polling."""
    with JOB_LOCK:
        for job_id, job in reversed(list(JOBS.items())):
            if (
                job.get("kind") == "vlm_library_pipeline"
                and _job_is_running(job)
            ):
                return {"active": True, "job_id": job_id}
    return {"active": False, "job_id": None}


@app.get("/category-review", response_class=HTMLResponse)
def category_review_record(run_id: str = ""):
    state_path = WORK_DIR / "whole_tree_dedup_state.json"
    history = WORK_DIR / "whole_tree_dedup_history"
    links = []
    for path in sorted(history.glob("*/report.json"), reverse=True):
        batch = path.parent.name
        links.append("<a href='/category-review?run_id=" + quote(batch) + "'>" + html_lib.escape(batch) + "</a>")
    navigation = "<p>历史批次：" + ("　".join(links) or "暂无记录") + "</p>"
    if not run_id and state_path.is_file():
        run_id = json.loads(state_path.read_text())["run_id"]
    if not run_id:
        return HTMLResponse("<html lang='zh-CN'><meta charset='utf-8'>" + navigation + "<p>暂无当前已应用的类别去重结果。</p></html>")
    snapshot = history / run_id
    if snapshot.resolve().parent != history.resolve():
        raise HTTPException(status_code=400, detail="类别去重记录路径无效")
    if not (snapshot / "report.json").is_file() or not (snapshot / "manifest.json").is_file():
        raise HTTPException(status_code=404, detail="类别去重记录不存在或尚未生成")
    report = json.loads((snapshot / "report.json").read_text())
    status = json.loads((snapshot / "manifest.json").read_text()).get("status", "reviewing")
    initial = json.loads((snapshot / "initial_tree.json").read_text())
    names = {n["id"]: n.get("label_zh", "待核对类别") for n in initial["nodes"]}
    lines = ["全树类别去重记录", f"批次：{report['run_id']}",
             "状态：" + {"applied": "已应用", "undone": "已撤销", "rolled_back": "失败后已恢复", "reviewing": "审核中", "applying": "保存中"}.get(status, "待核对"),
             f"分类节点：{report['before_nodes']} → {report['after_nodes']}",
             f"保留物体：{report['objects']}；最终物体簇：{report['clusters']}",
             f"待核对物体：{report['review_objects']}", "", "类别合并方案："]
    for group in report["plan"]["merges"]:
        labels = "、".join(names.get(i, i) for i in group["source_ids"])
        lines.extend([f"{labels} → {group['name_zh']}",
                      f"保留节点：{group['keep_id']}；来源节点：{'、'.join(group['source_ids'])}",
                      f"依据：{group.get('reason', '模型确认同一基础类型')}"])
    lines.append("\n需要逐物体细分的上位类型：")
    for item in report["plan"]["refinements"]:
        lines.append(f"{names.get(item['node_id'], item['node_id'])}：{item.get('reason', '需要确认具体类型')}")
    lines.append("\n不同实体的分名方案：")
    for item in report["plan"].get("renames", []):
        lines.append(f"{names.get(item['node_id'], item['node_id'])} → {item['name_zh']}：{item.get('reason', '保留不同实体')}")
    lines.append("\n待核对类型：")
    for item in report["plan"]["review"]:
        lines.append(f"{names.get(item['node_id'], item['node_id'])}：{item.get('reason', '类别关系尚不确定')}")
    lines.extend(["", "逐物体细分记录："])
    for item in report["refinements"]:
        decision = item["decision"]
        target = decision["target_id"]
        label = "待核对" if target == "UNRESOLVED" else (
            decision["new_type"]["name_zh"] if target == "NEW" else names.get(target, target))
        lines.append(f"物体 {item['instance_id']}：{names.get(item['source_id'], item['source_id'])} → {label}")
    content = html_lib.escape("\n".join(lines))
    return HTMLResponse("<html lang='zh-CN'><meta charset='utf-8'><title>全树类别去重记录</title>"
        "<body style='padding:24px;font:16px system-ui'><a href='/dedup'>返回人工调整树</a>" + navigation +
        "<pre style='white-space:pre-wrap;line-height:1.8'>" + content + "</pre></body></html>")


@app.post("/api/dedup/decision")
def save_dedup_decision(request: DedupDecision):
    _assert_no_model_job()
    with DEDUP_LOCK:
        data = dedup_data()
        valid_pairs = {item["pair_id"] for item in data["pairs"]}
        if request.pair_id not in valid_pairs:
            raise HTTPException(status_code=404, detail="去重候选不存在")
        try:
            decisions = json.loads(DEDUP_DECISIONS.read_text()) if DEDUP_DECISIONS.is_file() else {}
        except json.JSONDecodeError:
            decisions = {}
        pair = next(item for item in data["pairs"] if item["pair_id"] == request.pair_id)
        valid_instances = {pair["left_instance_id"], pair["right_instance_id"]}
        if request.decision == "merge" and request.canonical_instance_id not in valid_instances:
            raise HTTPException(status_code=400, detail="人工合并时必须选择左图或右图作为主图")
        if request.decision == "pending":
            decisions.pop(request.pair_id, None)
        else:
            decisions[request.pair_id] = {
                "decision": request.decision,
                "canonical_instance_id": (
                    request.canonical_instance_id if request.decision == "merge" else None
                ),
            }
        previous = DEDUP_DECISIONS.read_bytes() if DEDUP_DECISIONS.is_file() else None
        previous_candidates = (
            DEDUP_CANDIDATES.read_bytes() if DEDUP_CANDIDATES.is_file() else None
        )
        _write_json_atomic(DEDUP_DECISIONS, decisions)
        try:
            output = _run_library_build(reuse_candidates=True)
        except Exception:
            _restore_file(DEDUP_DECISIONS, previous)
            _restore_file(DEDUP_CANDIDATES, previous_candidates)
            raise
        return {
            "ok": True,
            "decision": request.decision,
            "build_output": output,
            "dedup": dedup_data(),
        }


@app.post("/api/dedup/cluster-decision")
def save_dedup_cluster_decision(request: DedupClusterDecision):
    _assert_no_model_job()
    with DEDUP_LOCK:
        return _save_dedup_cluster_decision_locked(request)


def _save_dedup_cluster_decision_locked(request: DedupClusterDecision):
    data = dedup_data()
    requested_ids = set(request.instance_ids)
    cluster = next(
        (item for item in data["clusters"] if set(item["member_ids"]) == requested_ids),
        None,
    )
    if cluster is None:
        raise HTTPException(status_code=409, detail="候选簇已经变化，请刷新页面")
    selected_ids = set(request.selected_ids)
    if not selected_ids.issubset(requested_ids):
        raise HTTPException(status_code=400, detail="所选物体不属于当前候选簇")
    if request.decision == "merge_selected" and len(selected_ids) < 2:
        raise HTTPException(status_code=400, detail="至少选择两个物体才能合并")
    if request.decision == "exclude_selected" and not selected_ids:
        raise HTTPException(status_code=400, detail="请至少选择一个要移出的物体")
    if request.decision in {"merge_selected", "exclude_selected"} and selected_ids == requested_ids:
        raise HTTPException(status_code=400, detail="部分操作必须至少保留一个未选物体")
    try:
        decisions = json.loads(DEDUP_DECISIONS.read_text()) if DEDUP_DECISIONS.is_file() else {}
    except json.JSONDecodeError:
        decisions = {}

    objects = {item["instance_id"]: item for item in cluster["members"]}
    canonical_pool = selected_ids if request.decision == "merge_selected" else requested_ids
    canonical_id = max(
        canonical_pool,
        key=lambda instance_id: objects[instance_id].get("quality_score", 0.0),
    )
    for pair in data["pairs"]:
        left_id, right_id = pair["left_instance_id"], pair["right_instance_id"]
        if left_id not in requested_ids or right_id not in requested_ids:
            continue
        left_selected, right_selected = left_id in selected_ids, right_id in selected_ids
        is_cross_selection = left_selected != right_selected
        if request.decision == "reject" or (
            request.decision in {"merge_selected", "exclude_selected"}
            and is_cross_selection
        ):
            decisions[pair["pair_id"]] = {
                "decision": "reject", "canonical_instance_id": None,
            }
        elif (
            request.decision == "merge"
            or request.decision == "merge_selected" and left_selected and right_selected
        ) and pair["decision"] in {"pending", "auto_merge", "merge"}:
            edge_canonical = canonical_id if canonical_id in {left_id, right_id} else max(
                (left_id, right_id),
                key=lambda instance_id: objects[instance_id].get("quality_score", 0.0),
            )
            decisions[pair["pair_id"]] = {
                "decision": "merge", "canonical_instance_id": edge_canonical,
            }

    previous = DEDUP_DECISIONS.read_bytes() if DEDUP_DECISIONS.is_file() else None
    previous_candidates = (
        DEDUP_CANDIDATES.read_bytes() if DEDUP_CANDIDATES.is_file() else None
    )
    _write_json_atomic(DEDUP_DECISIONS, decisions)
    try:
        output = _run_library_build(reuse_candidates=True)
    except Exception:
        _restore_file(DEDUP_DECISIONS, previous)
        _restore_file(DEDUP_CANDIDATES, previous_candidates)
        raise
    return {"ok": True, "build_output": output, "dedup": dedup_data()}


@app.post("/api/new-library/{obj_id}/attributes")
def update_library_attributes(obj_id: str, request: AttributeUpdate):
    _assert_no_model_job()
    with DEDUP_LOCK:
        library = load_library()
        item = library.get(obj_id)
        if item is None:
            raise HTTPException(status_code=404, detail="新物体库中没有这个对象")
        allowed = {"category", "color", "size", "material", "shape", "texture"}
        attributes = {
            key: value for key, value in request.attributes.items() if key in allowed
        }
        if not attributes:
            raise HTTPException(status_code=400, detail="没有可保存的属性")
        try:
            overrides = json.loads(ATTRIBUTE_OVERRIDES.read_text()) if ATTRIBUTE_OVERRIDES.is_file() else {}
        except json.JSONDecodeError:
            overrides = {}
        affected_ids = {
            source["instance_id"] for source in item.get("source_instances", [])
        }
        for source in item.get("source_instances", []):
            instance_id = source["instance_id"]
            overrides[instance_id] = {**overrides.get(instance_id, {}), **attributes}
        previous_overrides = (
            ATTRIBUTE_OVERRIDES.read_bytes() if ATTRIBUTE_OVERRIDES.is_file() else None
        )
        _write_json_atomic(ATTRIBUTE_OVERRIDES, overrides)
        try:
            current_items = list(_dedup_tree_items().values())
            previous_layout = (
                load_dedup_tree_layout() if DEDUP_TREE_PATH.is_file() else None
            )
            if "category" in attributes:
                settings = (previous_layout or {}).get("settings", {})
                layout = generate_dedup_tree_layout(
                    current_items,
                    float(settings.get("clip_threshold", 0.75)),
                    float(settings.get("attribute_threshold", 0.50)),
                )
                if previous_layout is not None:
                    previous_layout, _ = backfill_layout_instance_fingerprints(
                        previous_layout, current_items
                    )
                    old_fingerprints = dict(
                        previous_layout.get("instance_fingerprints", {})
                    )
                    for instance_id in affected_ids:
                        old_fingerprints.pop(instance_id, None)
                    previous_layout["instance_fingerprints"] = old_fingerprints
                    layout = inherit_unchanged_adjustments(previous_layout, layout)
                rebuilt = _rebuild_library_serialized(layout)
                save_dedup_tree_layout(
                    layout, archive_existing=previous_layout is not None
                )
            else:
                from stage4_dedup import items_fingerprint

                if previous_layout is None:
                    layout = generate_dedup_tree_layout(current_items)
                else:
                    layout = deepcopy(previous_layout)
                    layout["source_fingerprint"] = items_fingerprint(current_items)
                rebuilt = _rebuild_library_serialized(layout)
                save_dedup_tree_layout(
                    layout, archive_existing=previous_layout is not None
                )
        except Exception:
            _restore_file(ATTRIBUTE_OVERRIDES, previous_overrides)
            raise
        return {
            "ok": True,
            "build_output": f"Rebuilt {len(rebuilt)} objects from editable tree",
        }


@app.get("/review", response_class=HTMLResponse)
def review_page():
    if not REVIEW_TEMPLATE.is_file():
        return HTMLResponse("<h1>找不到掩码审核页面模板</h1>", status_code=500)
    page = REVIEW_TEMPLATE.read_text()
    if OFFLINE_REVIEW:
        page = page.replace(
            "</head>",
            "<style>#trackBtn,#trackAllBtn{display:none!important}</style></head>",
        )
    return HTMLResponse(page)


@app.get("/object-links", response_class=HTMLResponse)
def object_links_page():
    if not OBJECT_LINK_TEMPLATE.is_file():
        return HTMLResponse("<h1>找不到名词编号审核页面模板</h1>", status_code=500)
    return HTMLResponse(OBJECT_LINK_TEMPLATE.read_text())


def _object_link_manifest() -> dict:
    if not OBJECT_LINK_MANIFEST.is_file():
        raise HTTPException(
            status_code=404,
            detail="尚未生成物体名词映射，请先运行 python object_text_linker.py --generate",
        )
    try:
        return json.loads(OBJECT_LINK_MANIFEST.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"物体名词映射损坏：{exc}") from exc


@lru_cache(maxsize=4096)
def _object_link_episode_videos(dataset: str, episode_index: int) -> tuple[Path, ...]:
    """Return every camera video for an episode, contained inside the source root."""
    dataset_dir = (OBJECT_LINK_DATASETS / dataset).resolve()
    try:
        dataset_dir.relative_to(OBJECT_LINK_DATASETS.resolve())
    except ValueError:
        return ()
    if not dataset_dir.is_dir():
        return ()
    name = f"episode_{episode_index:06d}.mp4"
    return tuple(sorted(path.resolve() for path in dataset_dir.glob(f"videos/*/*/{name}")))


@lru_cache(maxsize=2048)
def _object_link_task_episode(dataset: str, source_text: str) -> int | None:
    """Find a representative episode containing a dataset-level task string."""
    episodes = OBJECT_LINK_DATASETS / dataset / "meta" / "episodes.jsonl"
    if not episodes.is_file():
        return None
    wanted = source_text.strip().casefold().rstrip(".")
    try:
        with episodes.open() as handle:
            for fallback_index, line in enumerate(handle):
                record = json.loads(line)
                tasks = record.get("tasks", [])
                if any(str(task).strip().casefold().rstrip(".") == wanted for task in tasks):
                    return int(record.get("episode_index", fallback_index))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return None


def _object_link_media(mention: dict) -> dict:
    source_path = str(mention.get("source_path", ""))
    line_index = int(mention.get("line_index", 0))
    dataset = str(mention.get("dataset", ""))
    is_task = source_path.endswith("/meta/tasks.jsonl")
    episode_index = (
        _object_link_task_episode(dataset, str(mention.get("source_text", "")))
        if is_task else line_index
    )
    relation = "representative" if is_task else "episode"
    if episode_index is None:
        episode_index = 0
        relation = "fallback"
    videos = _object_link_episode_videos(dataset, episode_index)
    streams = []
    for camera_index, path in enumerate(videos):
        query = (
            f"dataset={quote(dataset)}&episode={episode_index}"
            f"&camera={camera_index}"
        )
        streams.append({
            "camera": path.parent.name,
            "video_url": f"/api/object-links/media/video?{query}",
            "preview_url": f"/api/object-links/media/frame?{query}",
        })
    return {"episode_index": episode_index, "relation": relation, "streams": streams}


@app.get("/api/object-links")
def object_link_items(
    status: str = Query("pending"),
    q: str = Query(""),
    offset: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
):
    manifest = _object_link_manifest()
    library = load_library()
    mentions = manifest.get("mentions", [])
    stats = {}
    for mention in mentions:
        key = str(mention.get("status", "unresolved"))
        stats[key] = stats.get(key, 0) + 1
    query = q.strip().lower()
    filtered = []
    for mention in mentions:
        if status != "all" and mention.get("status") != status:
            continue
        haystack = " ".join(map(str, (
            mention.get("dataset", ""), mention.get("source_path", ""),
            mention.get("source_text", ""), mention.get("text", ""),
            " ".join(mention.get("candidate_ids", [])),
            " ".join(mention.get("selected_ids", [])),
        ))).lower()
        if query and query not in haystack:
            continue
        filtered.append(mention)
    page = []
    for mention in filtered[offset:offset + limit]:
        candidate_ids = list(dict.fromkeys([
            *mention.get("candidate_ids", []), *mention.get("selected_ids", [])
        ]))
        candidates = []
        for object_id in candidate_ids[:20]:
            item = library.get(object_id)
            if item is None:
                continue
            attributes = _chinese_attributes(item)
            canonical = str(item.get("canonical_path", ""))
            candidates.append({
                "id": object_id,
                "category": attributes.get("category", "待核对"),
                "color": attributes.get("color", "待核对"),
                "size": attributes.get("size", "待核对"),
                "material": attributes.get("material", "待核对"),
                "image_url": "/library/" + canonical.replace(
                    "objects/new_library/", "", 1
                ),
            })
        page.append({
            **mention,
            "candidates": candidates,
            "candidate_count": len(candidate_ids),
            "media": _object_link_media(mention),
        })
    return {
        "items": page,
        "total": len(filtered),
        "offset": offset,
        "limit": limit,
        "stats": stats,
    }


@app.get("/api/object-links/library/search")
def object_link_library_search(
    q: str = Query("", min_length=1),
    limit: int = Query(30, ge=1, le=100),
):
    library = load_library()
    query = q.strip().lower()
    results = []
    for object_id, item in library.items():
        attributes = item.get("attributes", {})
        attributes_zh = _chinese_attributes(item)
        haystack = " ".join([
            object_id,
            str(attributes.get("category", "")),
            str(attributes.get("color", "")),
            str(attributes.get("size", "")),
            str(attributes.get("material", "")),
            str(attributes.get("shape", "")),
            *map(str, attributes_zh.values()),
        ]).lower()
        if query not in haystack:
            continue
        canonical = str(item.get("canonical_path", ""))
        results.append({
            "id": object_id,
            "category": attributes_zh.get("category", "待核对"),
            "color": attributes_zh.get("color", "待核对"),
            "size": attributes_zh.get("size", "待核对"),
            "material": attributes_zh.get("material", "待核对"),
            "image_url": "/library/" + canonical.replace(
                "objects/new_library/", "", 1
            ),
        })
        if len(results) >= limit:
            break
    return {"items": results}


def _resolve_object_link_video(dataset: str, episode: int, camera: int) -> Path:
    videos = _object_link_episode_videos(dataset, episode)
    if camera < 0 or camera >= len(videos):
        raise HTTPException(status_code=404, detail="没有找到对应 episode 的相机视频")
    return videos[camera]


@app.get("/api/object-links/media/video")
def object_link_video(
    dataset: str = Query(...), episode: int = Query(..., ge=0),
    camera: int = Query(0, ge=0),
):
    return FileResponse(
        _resolve_object_link_video(dataset, episode, camera), media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/object-links/media/frame")
def object_link_frame(
    dataset: str = Query(...), episode: int = Query(..., ge=0),
    camera: int = Query(0, ge=0),
):
    video = _resolve_object_link_video(dataset, episode, camera)
    preview = OBJECT_LINK_PREVIEWS / dataset / f"episode_{episode:06d}_{camera}.jpg"
    if not preview.is_file() or preview.stat().st_mtime_ns < video.stat().st_mtime_ns:
        preview.parent.mkdir(parents=True, exist_ok=True)
        temp = preview.with_name(preview.name + ".tmp.jpg")
        command = [
            "ffmpeg", "-loglevel", "error", "-y", "-ss", "0.5", "-i", str(video),
            "-frames:v", "1", "-vf", "scale='min(960,iw)':-2", str(temp),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=30)
            temp.replace(preview)
        except (OSError, subprocess.SubprocessError) as exc:
            temp.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"无法提取视频画面：{exc}") from exc
    return FileResponse(
        preview, media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/object-links/{mention_id}")
def update_object_link(mention_id: str, request: ObjectLinkDecision):
    _assert_no_model_job()
    from object_text_linker import save_decision

    with EDIT_LOCK:
        try:
            mention = save_decision(
                mention_id, request.selected_ids, ignored=request.ignored
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="没有这个名词标注") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (OSError, json.JSONDecodeError, RuntimeError) as exc:
            raise HTTPException(status_code=500, detail=f"保存失败：{exc}") from exc
    return {"ok": True, "mention": mention}


@app.get("/api/review/sessions")
def review_sessions():
    return {"sessions": _review_sessions()}


@app.get("/api/review/session")
def review_session(session: str = Query(...), frame_id: str | None = Query(default=None)):
    directory = _resolve_review_session(session)
    return _review_payload(session, directory, frame_id)


@app.get("/api/review/frame-preview")
def review_frame_preview(
    session: str = Query(...), timestamp_seconds: float = Query(..., ge=0)
):
    directory = _resolve_review_session(session)
    video_path, _ = _session_video_and_fps(directory)
    duration = _video_duration_seconds(video_path)
    timestamp_seconds = min(timestamp_seconds, max(0.0, duration - 0.001))
    result = subprocess.run([
        "ffmpeg", "-v", "error", "-ss", f"{timestamp_seconds:.6f}",
        "-i", str(video_path), "-frames:v", "1",
        "-vf", "scale='min(1280,iw)':-2", "-q:v", "3",
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ], capture_output=True)
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode(errors="replace").strip()
        raise HTTPException(status_code=500, detail=f"关键帧预览失败：{detail}")
    return Response(
        content=result.stdout,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/review/action")
def review_action(request: ReviewAction):
    directory = _resolve_review_session(request.session)
    with EDIT_LOCK:
        if request.action == "undo":
            _restore_latest_snapshot(directory)
            return _review_payload(request.session, directory)

        manifest, state = _load_review_state(directory)
        frames = _manifest_review_frames(manifest)
        active_frame_id = str(
            request.frame_id
            or manifest.get("active_discovery_frame_id")
            or (frames[0]["frame_id"] if frames else "")
        )
        frames_by_id = {item["frame_id"]: item for item in frames}
        if active_frame_id not in frames_by_id:
            raise HTTPException(status_code=404, detail="当前关键帧不存在")
        by_id = {int(item["object_id"]): index for index, (item, _) in enumerate(state)}
        requested_ids = list(dict.fromkeys(request.object_ids))

        if request.action == "delete_keyframe":
            if len(frames) <= 1:
                raise HTTPException(status_code=409, detail="至少需要保留一张关键帧")
            deleted_index = next(
                index for index, frame in enumerate(frames)
                if frame["frame_id"] == active_frame_id
            )
            remaining_frames = [
                frame for frame in frames if frame["frame_id"] != active_frame_id
            ]
            next_frame = remaining_frames[
                min(deleted_index, len(remaining_frames) - 1)
            ]
            new_state = [
                pair for pair in state
                if _item_frame_id(pair[0], manifest) != active_frame_id
            ]
            manifest["discovery_frames"] = remaining_frames
            manifest["active_discovery_frame_id"] = next_frame["frame_id"]
            manifest["frame"] = next_frame["frame"]
            manifest["discovery_frame"] = {
                key: value for key, value in next_frame.items()
                if key not in {"frame_id", "frame", "object_count"}
            }

        elif request.action == "delete":
            if not requested_ids:
                raise HTTPException(status_code=400, detail="请先选择要删除的物体")
            missing = [value for value in requested_ids if value not in by_id]
            if missing:
                raise HTTPException(status_code=404, detail=f"找不到这些物体编号：{missing}")
            selected = set(requested_ids)
            new_state = [pair for pair in state if int(pair[0]["object_id"]) not in selected]

        elif request.action == "merge":
            if len(requested_ids) < 2:
                raise HTTPException(status_code=400, detail="合并至少需要选择两个物体")
            missing = [value for value in requested_ids if value not in by_id]
            if missing:
                raise HTTPException(status_code=404, detail=f"找不到这些物体编号：{missing}")
            selected = set(requested_ids)
            selected_pairs = [
                pair for pair in state if int(pair[0]["object_id"]) in selected
            ]
            selected_frame_ids = {
                _item_frame_id(item, manifest) for item, _ in selected_pairs
            }
            if len(selected_frame_ids) != 1:
                raise HTTPException(status_code=400, detail="只能合并同一关键帧的物体")
            merged_mask = np.logical_or.reduce([mask for _, mask in selected_pairs])
            merged_item = dict(selected_pairs[0][0])
            merged_item.update({
                "score": max(float(item.get("score", 1.0)) for item, _ in selected_pairs),
                "prompt": "manual_merge",
                "source": "manual_merge",
                "merged_from": requested_ids,
            })
            insert_at = min(by_id[value] for value in requested_ids)
            new_state = []
            for index, pair in enumerate(state):
                if index == insert_at:
                    new_state.append((merged_item, merged_mask))
                if int(pair[0]["object_id"]) not in selected:
                    new_state.append(pair)

        elif request.action in {"add_point", "add_negative_point"}:
            if len(requested_ids) != 1 or request.point is None or len(request.point) != 2:
                raise HTTPException(status_code=400, detail="请选择一个人工框并点击提示点")
            object_id = requested_ids[0]
            if object_id not in by_id:
                raise HTTPException(status_code=404, detail="人工框不存在")
            item, mask = state[by_id[object_id]]
            if item.get("source") not in {"manual_box", "sam3_box_refined"}:
                raise HTTPException(status_code=400, detail="关键点只能添加到人工框物体")
            if _item_frame_id(item, manifest) != active_frame_id:
                raise HTTPException(status_code=400, detail="人工框不属于当前关键帧")
            x, y = [float(value) for value in request.point]
            if not np.isfinite([x, y]).all():
                raise HTTPException(status_code=400, detail="关键点坐标无效")
            prompt_box = item.get("prompt_box", item.get("bbox", _mask_bbox(mask)))
            x1, y1, x2, y2 = [float(value) for value in prompt_box]
            if not (x1 <= x < x2 and y1 <= y < y2):
                raise HTTPException(status_code=400, detail="关键点必须位于人工框内部")
            point_field = (
                "prompt_points"
                if request.action == "add_point"
                else "prompt_negative_points"
            )
            points = [
                [float(point[0]), float(point[1])]
                for point in item.get(point_field, [])
                if isinstance(point, (list, tuple)) and len(point) == 2
            ]
            if not any((px - x) ** 2 + (py - y) ** 2 < 4 for px, py in points):
                points.append([x, y])
            new_state = []
            for candidate, candidate_mask in state:
                updated = dict(candidate)
                if int(candidate["object_id"]) == object_id:
                    updated[point_field] = points
                new_state.append((updated, candidate_mask))

        elif request.action == "clear_points":
            if len(requested_ids) != 1:
                raise HTTPException(status_code=400, detail="请选择一个人工框")
            object_id = requested_ids[0]
            if object_id not in by_id:
                raise HTTPException(status_code=404, detail="人工框不存在")
            new_state = []
            for candidate, candidate_mask in state:
                updated = dict(candidate)
                if int(candidate["object_id"]) == object_id:
                    updated.pop("prompt_points", None)
                    updated.pop("prompt_negative_points", None)
                new_state.append((updated, candidate_mask))

        else:
            if request.box is None or len(request.box) != 4:
                raise HTTPException(status_code=400, detail="新增物体需要四个框坐标")
            try:
                frame_path = resolve_project_path(frames_by_id[active_frame_id]["frame"])
                with Image.open(frame_path) as image:
                    width, height = image.size
            except (KeyError, OSError) as exc:
                raise HTTPException(status_code=500, detail=f"Cannot read discovery frame: {exc}")
            x1, y1, x2, y2 = [float(value) for value in request.box]
            x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
            y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
            ix1, iy1, ix2, iy2 = map(round, (x1, y1, x2, y2))
            if ix2 - ix1 < 3 or iy2 - iy1 < 3:
                raise HTTPException(status_code=400, detail="框选区域太小")
            mask = np.zeros((height, width), dtype=bool)
            mask[iy1:iy2, ix1:ix2] = True
            new_state = state + [({
                "score": 1.0,
                "prompt": "manual_box",
                "source": "manual_box",
                "prompt_box": [ix1, iy1, ix2, iy2],
                "prompt_points": [],
                "prompt_negative_points": [],
                "discovery_frame_id": active_frame_id,
                "source_frame_index": int(
                    frames_by_id[active_frame_id]["source_frame_index"]
                ),
                "source_frame": frames_by_id[active_frame_id]["frame"],
            }, mask)]

        _snapshot_review_state(directory)
        _write_review_state(directory, manifest, new_state)
        response_frame_id = (
            manifest["active_discovery_frame_id"]
            if request.action == "delete_keyframe"
            else active_frame_id
        )
        return _review_payload(request.session, directory, response_frame_id)


@app.post("/api/review/job")
def start_review_job(request: ReviewJobRequest):
    if OFFLINE_REVIEW and request.kind == "track":
        raise HTTPException(status_code=403, detail="离线审核包不包含视频跟踪功能")
    directory = _resolve_review_session(request.session)
    manifest, state = _load_review_state(directory)
    if request.kind == "refine" and not any(
        item.get("source") in {"manual_box", "sam3_box_refined"}
        and (
            request.frame_id is None
            or _item_frame_id(item, manifest) == request.frame_id
        )
        for item, _ in state
    ):
        raise HTTPException(status_code=400, detail="没有需要 SAM3 细化的人工框")
    if request.kind == "keyframe" and request.timestamp_seconds is None:
        raise HTTPException(status_code=400, detail="请选择关键帧时间")
    quality_weights = {
        "sharpness": request.quality_sharpness,
        "area": request.quality_area,
        "confidence": request.quality_confidence,
        "stability": request.quality_stability,
        "boundary": request.quality_boundary,
    }
    if request.kind == "track" and sum(quality_weights.values()) <= 0:
        raise HTTPException(status_code=400, detail="质量权重不能全部为 0")
    video_path, _ = _session_video_and_fps(directory)
    sample_fps = 1.0

    with JOB_LOCK:
        for job in JOBS.values():
            if _job_is_running(job):
                raise HTTPException(status_code=409, detail="已有模型任务正在运行")
        job_id = uuid.uuid4().hex
        log_dir = directory / ".jobs"
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / f"{request.kind}-{job_id}.log"

        if request.kind in {"refine", "keyframe"}:
            job = {
                "process": None,
                "thread": None,
                "return_code": None,
                "cancel_event": threading.Event(),
                "log_path": log_path,
                "kind": request.kind,
                "session": request.session,
                "cancel_requested": False,
            }
            if request.kind == "refine":
                target = _run_resident_refine_job
                thread_args = (
                    job_id,
                    directory,
                    video_path,
                    str(manifest.get("prompt") or "object"),
                    request.frame_id,
                )
            else:
                target = _run_resident_keyframe_job
                thread_args = (
                    job_id, directory, video_path, float(request.timestamp_seconds)
                )
            thread = threading.Thread(
                target=target,
                args=thread_args,
                name=f"sam3-{request.kind}-{job_id[:8]}",
                daemon=True,
            )
            job["thread"] = thread
            JOBS[job_id] = job
            thread.start()
            return {"job_id": job_id, "kind": request.kind}

        _unload_resident_sam3()
        command = [
            sys.executable,
            str(BASE_DIR / "stage1_track_select.py"),
            "--video", str(video_path),
            "--sample-fps", str(sample_fps),
            "--stage", "track",
        ]
        command.extend([
            "--quality-sharpness", str(quality_weights["sharpness"]),
            "--quality-area", str(quality_weights["area"]),
            "--quality-confidence", str(quality_weights["confidence"]),
            "--quality-stability", str(quality_weights["stability"]),
            "--quality-boundary", str(quality_weights["boundary"]),
            "--quality-min-relative-area", str(request.quality_min_relative_area),
            "--quality-min-stability", str(request.quality_min_stability),
            "--quality-min-sharpness-quantile", str(request.quality_min_sharpness_quantile),
        ])
        environment = os.environ.copy()
        environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        with log_path.open("w") as log_file:
            process = subprocess.Popen(
                command,
                cwd=BASE_DIR,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        JOBS[job_id] = {
            "process": process,
            "log_path": log_path,
            "kind": request.kind,
            "session": request.session,
            "cancel_requested": False,
        }
    return {"job_id": job_id, "kind": request.kind}


@app.get("/api/review/job/{job_id}")
def review_job_status(job_id: str):
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在或服务已重启")
        return_code = _job_return_code(job)
        try:
            log_text = job["log_path"].read_text(errors="replace")[-8000:]
        except OSError:
            log_text = ""
        progress = _parse_progress(log_text)
    return {
        "job_id": job_id,
        "kind": job["kind"],
        "running": return_code is None,
        "return_code": return_code,
        "cancelled": bool(job.get("cancel_requested", False)),
        "log": log_text,
        "progress": progress,
    }


@app.post("/api/review/job/{job_id}/cancel")
def cancel_review_job(job_id: str):
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在或服务已重启")
        if not _job_is_running(job):
            return {
                "job_id": job_id,
                "cancelled": bool(job.get("cancel_requested", False)),
                "already_finished": True,
            }
        _stop_job_process(job)
        return {
            "job_id": job_id,
            "cancelled": True,
            "already_finished": False,
        }


@app.post("/api/review/job/all")
def start_all_tracking_job(request: ReviewBatchTrackRequest):
    if OFFLINE_REVIEW:
        raise HTTPException(status_code=403, detail="离线审核包不包含批量跟踪功能")
    """Track only review manifests changed since their last successful track."""
    quality_weights = {
        "sharpness": request.quality_sharpness,
        "area": request.quality_area,
        "confidence": request.quality_confidence,
        "stability": request.quality_stability,
        "boundary": request.quality_boundary,
    }
    if sum(quality_weights.values()) <= 0:
        raise HTTPException(status_code=400, detail="质量权重不能全部为 0")
    dirty_count = sum(item["tracker_dirty"] for item in _review_sessions())
    if not dirty_count:
        raise HTTPException(status_code=409, detail="没有需要重新跟踪的数据")
    with JOB_LOCK:
        for job in JOBS.values():
            if _job_is_running(job):
                raise HTTPException(status_code=409, detail="已有模型任务正在运行")
        _unload_resident_sam3()
        job_id = uuid.uuid4().hex
        log_dir = TRACKS_DIR / ".jobs"
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / f"track-all-{job_id}.log"
        command = [
            sys.executable,
            str(BASE_DIR / "stage1_track_select.py"),
            "--stage", "track",
            "--sample-fps", "1.0",
            "--continue-on-error",
            "--dirty-only",
            "--quality-sharpness", str(quality_weights["sharpness"]),
            "--quality-area", str(quality_weights["area"]),
            "--quality-confidence", str(quality_weights["confidence"]),
            "--quality-stability", str(quality_weights["stability"]),
            "--quality-boundary", str(quality_weights["boundary"]),
            "--quality-min-relative-area", str(request.quality_min_relative_area),
            "--quality-min-stability", str(request.quality_min_stability),
            "--quality-min-sharpness-quantile",
            str(request.quality_min_sharpness_quantile),
        ]
        environment = os.environ.copy()
        environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        with log_path.open("w") as log_file:
            process = subprocess.Popen(
                command,
                cwd=BASE_DIR,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        JOBS[job_id] = {
            "process": process,
            "log_path": log_path,
            "kind": "track_all",
            "session": "all",
            "cancel_requested": False,
        }
    return {"job_id": job_id, "kind": "track_all", "dirty_count": dirty_count}


@app.get("/", include_in_schema=False)
def root():
    """The primary UI builds a new library; never land on bundled sample data."""
    return RedirectResponse(url="/review", status_code=307)


@app.get("/new-library", response_class=HTMLResponse)
def index(
    category: str = Query("", description="Filter by category"),
    color: str = Query("", description="Filter by color"),
    material: str = Query("", description="Filter by material"),
    sort: str = Query("count", description="Sort: count | category | color"),
):
    lib = load_library()
    objects = list(lib.values())

    # Extract for filters
    all_categories = sorted(set(o["attributes"].get("category", "?") for o in objects))
    all_colors = sorted(set(o["attributes"].get("color", "?") for o in objects))
    all_materials = sorted(set(o["attributes"].get("material", "?") for o in objects))
    category_labels = _category_filter_labels(objects)
    color_labels = {o["attributes"].get("color", "?"): _chinese_attributes(o)["color"] for o in objects}
    material_labels = {o["attributes"].get("material", "?"): _chinese_attributes(o)["material"] for o in objects}

    # Apply filters
    if category:
        objects = [o for o in objects if o["attributes"].get("category") == category]
    if color:
        objects = [o for o in objects if o["attributes"].get("color") == color]
    if material:
        objects = [o for o in objects if o["attributes"].get("material") == material]

    # Sort
    if sort == "count":
        objects.sort(key=lambda o: o["instance_count"], reverse=True)
    elif sort == "category":
        objects.sort(key=lambda o: o["attributes"].get("category", ""))
    elif sort == "color":
        objects.sort(key=lambda o: o["attributes"].get("color", ""))

    filters_html = _build_filters(
        all_categories, all_colors, all_materials, category, color, material,
        sort, category_labels, color_labels, material_labels,
    )
    filters_html += '''
        <form action="/new-object/by-path" method="get">
            <input type="search" name="path_id" aria-label="路径或组合 ID" placeholder="输入路径或组合 ID" required>
            <button type="submit">查找物体</button>
            <a href="/api/new-library/export" download="object-library.json">导出物体库 JSON</a>
        </form>'''

    cards = ""
    for obj in objects:
        canonical = obj["canonical_path"]
        canonical_url = "/library/" + canonical.replace("objects/new_library/", "", 1)
        attr = _chinese_attributes(obj)
        display_name = str(
            obj.get("display_name_zh") or obj.get("tree_cluster_name")
            or attr.get("category") or obj.get("name") or "待核对物体"
        )
        path_id = html_lib.escape(obj.get('path_id', ''))
        path_label = f'<div class="sub">{path_id}</div>' if path_id else ''
        cards += f"""
        <a href="/new-object/{obj['id']}" class="card">
            <img src="{canonical_url}" loading="lazy">
            <div class="card-info">
                <div class="name">{html_lib.escape(display_name)}</div>
                {path_label}
                <div class="sub">{attr.get('color', '?')} · {attr.get('size', '?')} · {attr.get('material', '?')}</div>
                <div class="count">{obj['instance_count']} 个实例</div>
            </div>
        </a>"""

    return HTML_TEMPLATE.format(
        title=f"物体库（{len(objects)} 个物体）",
        filters=filters_html,
        content=cards,
        count=len(objects),
    )


@app.get('/api/new-library/export')
def export_library():
    result = {}
    for uid, obj in load_library().items():
        path = obj.get('path_id')
        if path:
            sources = [
                {**source, 'combined_id': instance_path_id(path, source['instance_id'])}
                for source in obj.get('source_instances', [])
            ]
            obj = {**obj, 'source_instances': sources}
        result[uid] = obj
    return result


@app.get('/new-object/by-path')
def object_by_path(path_id: str):
    path, separator, instance_query = path_id.strip().lower().partition('@')
    path = path.strip('/')
    for obj in load_library().values():
        if not path or (obj.get('path_id') != path and path not in obj.get('path_aliases', [])):
            continue
        target = '/new-object/' + quote(obj['id'], safe='')
        if separator:
            for source in obj.get('source_instances', []):
                if source['instance_id'].lower() == instance_query:
                    return RedirectResponse(target + '#instance-' + quote(source['instance_id'], safe=''), status_code=303)
            raise HTTPException(status_code=404, detail='此簇中没有该实例，请检查组合 ID')
        return RedirectResponse(target, status_code=303)
    raise HTTPException(status_code=404, detail='找不到该路径对应的物体簇')


@app.get("/new-object/{obj_id}", response_class=HTMLResponse)
def object_detail(obj_id: str):
    lib = load_library()
    obj = lib.get(obj_id)
    if not obj:
        return HTMLResponse(f"<h1>找不到物体 {html_lib.escape(obj_id)}</h1>", status_code=404)

    attr = _chinese_attributes(obj)
    canonical = obj["canonical_path"]
    canonical_url = "/library/" + canonical.replace("objects/new_library/", "", 1)

    instances_html = ""
    path_id = obj.get('path_id', '')
    copied_by_id = {
        Path(path).name.split("_best.jpg", 1)[0]: path
        for path in obj.get("instances", [])
    }
    for source in obj.get("source_instances", []):
        instance_id = source["instance_id"]
        inst = copied_by_id.get(instance_id)
        if not inst:
            continue
        inst_path = inst.replace("objects/new_library/", "", 1)
        session = html_lib.escape(str(source.get("session_key", "来源待核对")))
        object_id = html_lib.escape(str(source.get("object_id", "?")))
        quality = float(source.get("representative_quality_score", 0.0))
        primary = " · 主图" if instance_id == obj.get("canonical_instance_id") else ""
        combined_id = instance_path_id(path_id, instance_id)
        instance_link = ''
        if combined_id:
            instance_link = (f'<a href="/dedup?path_id={quote(combined_id, safe="")}">'
                             f'<code>{html_lib.escape(combined_id)}</code></a>')
        anchor = html_lib.escape('instance-' + instance_id, quote=True)
        instances_html += (
            f'<div class="instance-card" id="{anchor}"><img src="/library/{inst_path}" loading="lazy">'
            f'<div><b>物体 #{object_id}{primary}</b><br>质量 {quality:.3f}<br>'
            f'{instance_link}<span>{session}</span></div></div>'
        )

    def value(key):
        return html_lib.escape(str(attr.get(key, "待核对")), quote=True)

    path_label = ''
    if path_id:
        path_label = (f'<p class="muted">路径 ID <code>{html_lib.escape(path_id)}</code> '
                      f'<a href="/dedup?path_id={quote(path_id, safe="")}">在分类树中定位</a></p>')
    html = f"""
    <div class="detail">
        <a href="/new-library" class="back">← 返回新物体库</a>
        <div class="detail-main">
            <img class="canonical" src="{canonical_url}">
            <div class="detail-attrs" id="attributeForm">
                <h2>{html_lib.escape(str(obj.get('name', obj['id'])))}</h2>
                {path_label}
                <p class="muted">内部 ID：{obj['id']}</p>
                <table>
                    <tr><td>类别</td><td><input data-key="category" value="{value('category')}"></td></tr>
                    <tr><td>颜色</td><td><input data-key="color" value="{value('color')}"></td></tr>
                    <tr><td>尺寸</td><td><input data-key="size" value="{value('size')}"></td></tr>
                    <tr><td>材质</td><td><input data-key="material" value="{value('material')}"></td></tr>
                    <tr><td>形状</td><td><input data-key="shape" value="{value('shape')}"></td></tr>
                    <tr><td>纹理</td><td><input data-key="texture" value="{value('texture')}"></td></tr>
                    <tr><td>实例数量</td><td><b>{obj['instance_count']}</b></td></tr>
                </table>
                <button onclick="saveAttributes()">保存人工修改</button>
                <span id="saveMessage"></span>
                <div id="attributeProgress" class="attribute-progress" hidden>
                    <div id="attributeProgressLabel">准备保存…</div>
                    <progress id="attributeProgressBar" max="100" value="0"></progress>
                    <span id="attributeProgressPercent">0%</span>
                </div>
            </div>
        </div>
        <h3>全部实例</h3>
        <div class="instances">{instances_html}</div>
    </div>
    <script>
    function setAttributeProgress(value,label) {{
      const box=document.getElementById('attributeProgress');
      const percent=Math.max(0,Math.min(100,Number(value)));
      box.hidden=false;
      document.getElementById('attributeProgressBar').value=percent;
      document.getElementById('attributeProgressPercent').textContent=percent.toFixed(0)+'%';
      document.getElementById('attributeProgressLabel').textContent=label;
    }}
    async function saveAttributes() {{
      const attributes={{}};
      document.querySelectorAll('#attributeForm [data-key]').forEach(input=>attributes[input.dataset.key]=input.value);
      const message=document.getElementById('saveMessage'),button=document.querySelector('#attributeForm button');
      button.disabled=true; message.textContent=' 保存中…'; setAttributeProgress(5,'正在提交属性修改…');
      try {{
        const response=await fetch('/api/new-library/{obj_id}/attributes',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{attributes}})}});
        setAttributeProgress(80,'物体库已重建，正在读取结果…');
        const data=await response.json();
        if(!response.ok)throw new Error(data.detail||response.status);
        setAttributeProgress(100,'属性和物体库已更新'); message.textContent=' 已保存并重建物体库';
      }} catch(error) {{
        setAttributeProgress(100,'保存失败：'+error.message); message.textContent=' 保存失败：'+error.message;
      }} finally {{ button.disabled=false; }}
    }}
    </script>"""
    return HTML_TEMPLATE.format(title=f"{obj_id} - {attr.get('category', '?')}",
                                filters="", content=html, count=0)


def _build_filters(cats, colors, materials, sel_cat, sel_color, sel_mat, sort,
                   category_labels, color_labels, material_labels):
    def select_opts(options, selected, name, empty_label, labels):
        html = f'<select name="{name}" onchange="this.form.submit()">'
        html += f'<option value="">{empty_label}</option>'
        for o in options:
            sel = "selected" if o == selected else ""
            html += f'<option value="{html_lib.escape(str(o), quote=True)}" {sel}>{html_lib.escape(str(labels.get(o, "待核对")))}</option>'
        html += '</select>'
        return html

    return f"""
    <form class="filters">
        {select_opts(cats, sel_cat, 'category', '全部类别', category_labels)}
        {select_opts(colors, sel_color, 'color', '全部颜色', color_labels)}
        {select_opts(materials, sel_mat, 'material', '全部材质', material_labels)}
        <select name="sort" onchange="this.form.submit()">
            <option value="count" {"selected" if sort=="count" else ""}>按实例数量降序</option>
            <option value="category" {"selected" if sort=="category" else ""}>按类别排序</option>
            <option value="color" {"selected" if sort=="color" else ""}>按颜色排序</option>
        </select>
    </form>"""


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
* {{ box-sizing:border-box; }}
:root {{ color-scheme:dark; --bg:#090d14; --panel:#111824; --panel2:#172131; --line:#263247; --text:#eef5ff; --muted:#91a0b5; --blue:#5aa9ff; }}
body {{ margin:0; font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
       background:radial-gradient(circle at 20% 0,#13233a 0,transparent 32%),var(--bg); color:var(--text); padding:28px; }}
h1 {{ margin:0 0 8px; font-size:1.65em; letter-spacing:-.02em; }}
.filters {{ display:flex; gap:10px; margin-bottom:20px; flex-wrap:wrap; }}
.filters select {{ padding:9px 12px; border-radius:8px; border:1px solid var(--line);
                    background:var(--panel2); color:var(--text); cursor:pointer; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr)); gap:14px; }}
.card {{ display:block; background:var(--panel); border:1px solid var(--line); border-radius:14px; overflow:hidden;
        text-decoration:none; color:#c8d3e1; transition:transform .18s,border-color .18s,box-shadow .18s; }}
.card:hover {{ transform:translateY(-4px); border-color:#476486; box-shadow:0 18px 35px #0005; }}
.card img {{ width:100%; aspect-ratio:1; object-fit:cover; }}
.card-info {{ padding:12px; }}
.card-info .name {{ color:#fff; font-weight:600; text-transform:capitalize; }}
.card-info .sub {{ font-size:.8em; color:var(--muted); margin-top:3px; }}
.card-info .count {{ font-size:.75em; color:#68788e; margin-top:6px; }}
.detail {{ max-width:980px; margin:0 auto; }}
.back {{ color:var(--blue); text-decoration:none; display:inline-block; margin-bottom:18px; }}
.detail-main {{ display:flex; gap:28px; margin-bottom:34px; flex-wrap:wrap; background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:18px; }}
.canonical {{ width:min(360px,100%); border-radius:12px; object-fit:contain; background:#05070a; }}
.detail-attrs table {{ border-collapse:collapse; }}
.detail-attrs td {{ padding:6px 16px 6px 0; color:var(--muted); }}
.detail-attrs td b {{ color:#eee; }}
.detail-attrs input {{ width:240px; max-width:48vw; padding:8px 10px; color:var(--text); background:var(--panel2); border:1px solid var(--line); border-radius:7px; }}
.detail-attrs button {{ margin-top:10px; padding:9px 14px; color:#fff; background:#176fc1; border:1px solid #318de0; border-radius:8px; cursor:pointer; }}
.detail-attrs button:disabled {{ opacity:.55; cursor:not-allowed; }}
.attribute-progress {{ width:300px; max-width:70vw; margin-top:12px; color:var(--muted); font-size:.78em; }}
.attribute-progress progress {{ width:250px; max-width:58vw; height:12px; margin:6px 7px 0 0; accent-color:#54d69a; }}
.instances {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(155px,1fr)); gap:10px; }}
.instances img {{ width:100%; aspect-ratio:1; object-fit:cover; border-radius:8px; }}
.instance-card {{ min-width:0; background:var(--panel); border:1px solid var(--line); padding:8px; border-radius:10px;
                  font-size:.72em; line-height:1.4; color:#aaa; }}
.instance-card b {{ color:#eee; }}
.instance-card:target {{ border-color:#60a5fa; outline:2px solid #60a5fa; scroll-margin-top:16px; }}
.instance-card code {{ overflow-wrap:anywhere; }}
.instance-card span {{ display:block; overflow-wrap:anywhere; margin-top:3px; }}
.summary {{ color:var(--muted); margin-bottom:18px; font-size:.9em; }}
.top-links {{ position:fixed; right:22px; top:20px; z-index:5; display:flex; gap:8px; }}
.top-links a {{ color:#dceeff; background:#17263a; border:1px solid #304866; border-radius:8px; padding:8px 11px; text-decoration:none; font-size:.82em; }}
@media(max-width:650px) {{ body {{ padding:18px; }} .top-links {{ position:static; margin-bottom:18px; }} .detail-attrs input {{ max-width:60vw; }} }}
</style>
</head>
<body>
<nav class="top-links"><a href="/review">关键帧审核</a><a href="/dedup">去重审核</a><a href="/object-links">名词 ID 审核</a></nav>
<h1>{title}</h1>
<div class="summary">共 {count} 个物体</div>
{filters}
<div class="grid">{content}</div>
</body>
</html>"""


if __name__ == "__main__":
    import argparse
    import socket
    import urllib.error
    import urllib.request
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument(
        "--auto-port",
        action="store_true",
        help="if the requested port is occupied, use the next available port",
    )
    args = parser.parse_args()

    def port_is_open(host: str, port: int) -> bool:
        probe_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        try:
            with socket.create_connection((probe_host, port), timeout=0.4):
                return True
        except OSError:
            return False

    def existing_viewer(host: str, port: int) -> bool:
        probe_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        try:
            with urllib.request.urlopen(
                f"http://{probe_host}:{port}/dedup", timeout=1.5
            ) as response:
                body = response.read(32768)
                return "人工调整图形树".encode("utf-8") in body
        except (OSError, urllib.error.URLError):
            return False

    if port_is_open(args.host, args.port):
        if existing_viewer(args.host, args.port):
            print(
                f"RoboCOIN Viewer is already running at "
                f"http://127.0.0.1:{args.port}"
            )
            raise SystemExit(0)
        if not args.auto_port:
            raise SystemExit(
                f"Port {args.port} is used by another program. "
                f"Use --port 8889 or --auto-port."
            )
        requested_port = args.port
        for candidate_port in range(requested_port + 1, requested_port + 101):
            if not port_is_open(args.host, candidate_port):
                args.port = candidate_port
                print(f"Port {requested_port} is occupied; using {args.port} instead.")
                break
        else:
            raise SystemExit("Could not find an available port in the next 100 ports.")

    uvicorn.run(app, host=args.host, port=args.port)
