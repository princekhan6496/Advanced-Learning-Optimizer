"""
tracker.py - Activity tracking with start/stop control.
Monitors active window title + app name, classifies into topics and activity types,
then updates the HMM belief state.
"""
import time
import platform
import threading
import re
from datetime import datetime
from typing import Optional, Tuple

import db
import model as ml
from utils import classify_window

# Polling interval in seconds
POLL_INTERVAL = 5.0

_tracker_thread: Optional[threading.Thread] = None
_stop_event = threading.Event()


# ─────────────────────────────────────────────
# PLATFORM-SPECIFIC WINDOW DETECTION
# ─────────────────────────────────────────────

def get_active_window() -> Tuple[str, str]:
    """
    Returns (app_name, window_title) for the currently focused window.
    Works on Windows, macOS, and Linux (X11).
    Returns ('unknown', 'unknown') on failure or when tracking is off.
    """
    system = platform.system()
    try:
        if system == "Windows":
            return _get_active_window_windows()
        elif system == "Darwin":
            return _get_active_window_macos()
        else:
            return _get_active_window_linux()
    except Exception:
        return ("unknown", "unknown")


def _get_active_window_windows() -> Tuple[str, str]:
    try:
        import ctypes
        import ctypes.wintypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        length = user32.GetWindowTextLengthW(hwnd)
        buff = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buff, length + 1)
        title = buff.value or "unknown"

        # Get process name
        pid = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        import psutil
        try:
            proc = psutil.Process(pid.value)
            app = proc.name().replace(".exe", "")
        except Exception:
            app = "unknown"
        return (app, title)
    except Exception:
        return ("unknown", "unknown")


def _get_active_window_macos() -> Tuple[str, str]:
    try:
        import subprocess
        script = """
        tell application "System Events"
            set frontApp to name of first application process whose frontmost is true
            set frontWindow to ""
            try
                set frontWindow to name of front window of application process frontApp
            end try
            return frontApp & "|" & frontWindow
        end tell
        """
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=2
        )
        parts = result.stdout.strip().split("|", 1)
        app = parts[0].strip() if parts else "unknown"
        title = parts[1].strip() if len(parts) > 1 else app
        return (app, title)
    except Exception:
        return ("unknown", "unknown")


def _get_active_window_linux() -> Tuple[str, str]:
    try:
        import subprocess
        # Try xdotool first
        result = subprocess.run(
            ["xdotool", "getactivewindow", "getwindowname"],
            capture_output=True, text=True, timeout=2
        )
        title = result.stdout.strip() or "unknown"

        # Get active PID for app name
        pid_result = subprocess.run(
            ["xdotool", "getactivewindow", "getwindowpid"],
            capture_output=True, text=True, timeout=2
        )
        try:
            import psutil
            pid = int(pid_result.stdout.strip())
            app = psutil.Process(pid).name()
        except Exception:
            app = "unknown"
        return (app, title)
    except Exception:
        # Fallback: try wmctrl
        try:
            import subprocess
            result = subprocess.run(
                ["xprop", "-root", "_NET_ACTIVE_WINDOW"],
                capture_output=True, text=True, timeout=2
            )
            return ("unknown", "unknown")
        except Exception:
            return ("unknown", "unknown")


# ─────────────────────────────────────────────
# TRACKING LOOP
# ─────────────────────────────────────────────

def _tracking_loop():
    """
    Core tracking loop. Runs in a background thread.
    Polls active window every POLL_INTERVAL seconds,
    accumulates duration, then logs + updates HMM.
    """
    last_app = None
    last_title = None
    last_topic = None
    last_activity_type = None
    session_start = time.time()

    while not _stop_event.is_set():
        # Respect tracking toggle
        if not db.get_tracking_state():
            _stop_event.wait(timeout=POLL_INTERVAL)
            continue

        app_name, window_title = get_active_window()
        topic, activity_type = classify_window(app_name, window_title)

        now = time.time()
        elapsed = now - session_start

        # When context switches (app/topic changes) or accumulated enough time
        context_changed = (app_name != last_app or topic != last_topic)

        if context_changed and last_topic is not None and elapsed >= POLL_INTERVAL:
            # Log the completed segment
            _log_and_update(
                app_name=last_app,
                window_title=last_title,
                topic=last_topic,
                activity_type=last_activity_type,
                duration_sec=elapsed,
            )
            session_start = now
        elif not context_changed and elapsed >= 30:
            # Flush current segment every 30 seconds for long sessions
            _log_and_update(
                app_name=app_name,
                window_title=window_title,
                topic=topic,
                activity_type=activity_type,
                duration_sec=elapsed,
            )
            session_start = now

        last_app = app_name
        last_title = window_title
        last_topic = topic
        last_activity_type = activity_type

        _stop_event.wait(timeout=POLL_INTERVAL)


def _log_and_update(app_name, window_title, topic, activity_type, duration_sec):
    """Log activity to DB and trigger HMM belief update."""
    if duration_sec < 2:
        return
    db.log_activity(app_name, window_title, topic, activity_type, duration_sec)
    if topic != "none" and activity_type != "distraction":
        ml.update_topic_belief(topic, duration_sec, activity_type)


# ─────────────────────────────────────────────
# PUBLIC CONTROL API
# ─────────────────────────────────────────────

def start_tracking():
    """Start the background tracking thread."""
    global _tracker_thread, _stop_event

    db.set_tracking_state(True)

    if _tracker_thread is not None and _tracker_thread.is_alive():
        return  # already running

    _stop_event.clear()
    _tracker_thread = threading.Thread(
        target=_tracking_loop,
        daemon=True,
        name="ActivityTracker"
    )
    _tracker_thread.start()


def stop_tracking():
    """Stop the tracking thread cleanly."""
    global _stop_event
    db.set_tracking_state(False)
    _stop_event.set()


def is_tracking_active() -> bool:
    return db.get_tracking_state()


def inject_manual_session(topic: str, activity_type: str,
                            duration_sec: float, app_name: str = "manual",
                            window_title: str = "Manual Entry"):
    """
    Manually inject a learning session (for testing or manual logging).
    """
    db.log_activity(app_name, window_title, topic, activity_type, duration_sec)
    result = ml.update_topic_belief(topic, duration_sec, activity_type)
    return result
