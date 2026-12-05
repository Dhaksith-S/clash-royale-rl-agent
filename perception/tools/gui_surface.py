"""Clickable local simulator surface for GUI-execution validation.

This is a real Tk window, not a browser mock.  It accepts the same two-click
interaction as the game (select a hand card, then place on an arena tile), reports
the exact client coordinates it received, and displays the C++ simulator state
published by the dashboard server.

    perception/.venv/Scripts/pythonw.exe perception/tools/gui_surface.py \
        --url http://127.0.0.1:8770 --token <server token>

The dashboard opens it with the same arguments.  It is deliberately small and
does not import torch, the detector or the engine; it is only a surface.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import sys
import threading
import time
import urllib.request
from pathlib import Path

import tkinter as tk


def _set_dpi_awareness() -> None:
    """Align Tk client coordinates with physical desktop pixels on Windows."""
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from live.gui_surface_protocol import (  # noqa: E402
    ARENA,
    CARD_Y,
    CARD_XS,
    TITLE,
    arena_rect,
    card_centres,
    client_to_slot,
    client_to_tile,
)

BG = "#070d16"
PANEL = "#0e1726"
LINE = "#24364f"
TEXT = "#d9e8ff"
MUTED = "#7890a8"
BLUE = "#4aa8ff"
RED = "#ff6461"
GOLD = "#f2c94c"
GREEN = "#54d69a"


class Surface:
    def __init__(self, root: tk.Tk, url: str, token: str):
        self.root = root
        self.url = url.rstrip("/")
        self.token = token
        self.state = {}
        self.last_error = ""
        self.last_click = None
        self.local_clicks = 0
        self._closed = False
        self._polling = False
        self._last_focus_req = 0
        self._last_match_id = None
        self._pending_action = None
        self._approval = None
        self._approval_answered = None
        self._approval_answered_for = None
        self._approval_buttons = {}
        self._last_connection = time.monotonic()
        self._registered = False
        self._post_queue: queue.Queue[tuple[str, dict]] = queue.Queue(maxsize=128)
        self._post_thread = threading.Thread(target=self._post_loop, name="surface-post", daemon=True)
        self._post_thread.start()

        screen_h = max(760, int(root.winfo_screenheight() or 1080))
        self.height = min(920, max(720, screen_h - 100))
        self.width = min(560, max(420, int(round(self.height * 560.0 / 920.0))))
        root.title(TITLE)
        root.geometry(f"{self.width}x{self.height}+80+30")
        root.configure(bg=BG)
        root.minsize(420, 720)
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_click)
        root.bind("<Configure>", self.on_resize)
        root.bind("<Escape>", self.on_escape)
        # The deployment prompt is answered here, before any click is sent.
        for key, approve in (("y", True), ("Y", True), ("n", False), ("N", False)):
            root.bind(f"<{key}>", lambda _event, ok=approve: self.answer_approval(ok))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(250, self.focus_surface)
        root.after(1200, self.ensure_visible)
        root.after(150, self.poll)
        root.after(100, self.redraw)

    def _release_topmost(self):
        try:
            if not self._closed:
                self.root.attributes("-topmost", False)
        except Exception:
            pass

    def focus_surface(self):
        try:
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.focus_force()
            self.root.after(450, self._release_topmost)
        except Exception:
            pass

    def ensure_visible(self):
        # Some launchers start a GUI child iconic even though Tk asks for a
        # normal window.  This surface is the execution target; its disappearance
        # must not silently leave a calibration pointing at a minimized window.
        if self._closed:
            return
        try:
            if self.root.state() == "iconic":
                self.root.deiconify()
                self.root.lift()
                self.root.focus_force()
                self.root.after(450, self._release_topmost)
        except Exception:
            pass
        if not self._closed:
            self.root.after(1200, self.ensure_visible)

    def on_resize(self, event):
        if event.widget is self.root:
            self.width, self.height = max(1, event.width), max(1, event.height)

    def _send_post(self, route: str, payload: dict) -> None:
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self.url + route, data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=2.0) as response:
                response.read()
                if route == "/api/gui_surface/register":
                    self._registered = True
        except Exception as exc:                    # noqa: BLE001
            self.last_error = f"POST {route}: {exc}"

    def _post_loop(self) -> None:
        # Strict FIFO delivery guarantees card click always precedes tile click.
        while True:
            route, payload = self._post_queue.get()
            try:
                self._send_post(route, payload)
            finally:
                self._post_queue.task_done()

    def post(self, route: str, payload: dict):
        try:
            self._post_queue.put_nowait((route, payload))
        except queue.Full:
            self.last_error = f"POST {route}: outgoing queue full"

    def answer_approval(self, approve: bool):
        """Report the operator's yes/no for the pending deployment."""
        pending = self._approval
        if not pending or self._approval_answered is not None:
            return
        # Clear the prompt here, not on the next poll: the approved clicks arrive
        # within ~50 ms and would otherwise be swallowed as prompt clicks.
        self._approval = None
        self._approval_answered = bool(approve)
        self._approval_answered_for = pending.get("decisionId")
        self.post("/api/gui_surface/approval", {
            "token": self.token,
            "matchId": pending.get("matchId"),
            "decisionId": pending.get("decisionId"),
            "approve": bool(approve),
            "at": time.time(),
        })
        self.redraw()

    def on_click(self, event):
        if self._approval:
            # The arena is not live until the prompt is answered.
            for name, (bx0, by0, bx1, by1) in self._approval_buttons.items():
                if bx0 <= event.x <= bx1 and by0 <= event.y <= by1:
                    self.answer_approval(name == "yes")
                    return
            return
        w = max(1, self.canvas.winfo_width() or self.width)
        h = max(1, self.canvas.winfo_height() or self.height)
        self.width, self.height = w, h
        slot = client_to_slot(event.x, event.y, w, h)
        tile = client_to_tile(event.x, event.y, w, h)
        if slot is None and tile is None:
            return
        self.local_clicks += 1
        self.last_click = {
            "x": int(event.x), "y": int(event.y),
            "slot": slot, "tile": list(tile) if tile else None,
            "at": time.time(),
        }
        self.post("/api/gui_surface/click", {
            "token": self.token,
            **(self._pending_action or {}),
            "x": int(event.x), "y": int(event.y),
            "width": w, "height": h,
            "slot": slot, "tile": list(tile) if tile else None,
            "at": time.time(),
        })
        self.redraw()

    def on_escape(self, _event=None):
        self.post("/api/command", {"command": "emergency", "source": "gui-surface-esc"})

    def poll(self):
        if self._closed:
            return
        if not self._polling:
            self._polling = True
            def worker():
                try:
                    with urllib.request.urlopen(
                            self.url + "/api/gui_surface/state", timeout=1.2) as response:
                        data = json.loads(response.read().decode("utf-8"))
                    self._last_connection = time.monotonic()
                    mid = data.get("matchId")
                    if mid != self._last_match_id:
                        self._last_match_id = mid
                        self.last_click = None
                        self._approval = None
                        self._approval_answered = None
                        self._approval_answered_for = None
                    self.state = data
                    pending = data.get("pendingAction")
                    if pending != self._pending_action:
                        self._pending_action = pending
                        if pending:
                            self.post("/api/gui_surface/armed", {"token": self.token, **pending})
                    approval = data.get("pendingApproval")
                    if approval and approval.get("decisionId") == self._approval_answered_for:
                        approval = None      # already answered; do not re-arm
                    if approval != self._approval:
                        self._approval = approval
                        self._approval_answered = None
                    self.last_error = ""
                    req_id = int(((data.get("surface") or {}).get("focusReq") or 0))
                    if req_id > self._last_focus_req:
                        self._last_focus_req = req_id
                        try:
                            self.root.after(0, self.focus_surface)
                        except Exception:
                            pass
                except Exception as exc:                    # noqa: BLE001
                    self.last_error = f"state: {exc}"
                    if not self._closed and time.monotonic() - self._last_connection > 5:
                        self.root.after(0, self.close)
                finally:
                    self._polling = False
            threading.Thread(target=worker, daemon=True).start()
        self.root.after(45, self.poll)

    def register(self):
        if self._closed or self._registered:
            return
        self.post("/api/gui_surface/register", {
            "token": self.token, "title": TITLE,
            "width": self.width, "height": self.height,
            "pid": os.getpid(),
            "at": time.time(),
        })
        self.root.after(650, self.register)

    def close(self):
        self._closed = True
        self._send_post("/api/gui_surface/close", {"token": self.token})
        try:
            self.root.destroy()
        except Exception:
            pass

    # -------------------------------------------------------------- drawing
    def redraw(self):
        c = self.canvas
        w, h = max(1, c.winfo_width()), max(1, c.winfo_height())
        self.width, self.height = w, h
        c.delete("all")
        # Header
        c.create_rectangle(0, 0, w, 52, fill="#0a1321", outline="")
        c.create_text(16, 18, anchor="w", text="ELIXIRMIND", fill=TEXT,
                      font=("Segoe UI", 14, "bold"))
        env = self.state.get("environment") or "local-gui-surface"
        match_id = self.state.get("matchId")
        ex = self.state.get("execution") or {}
        if env == "local-simulator-mirror":
            env_label = f"SIM MIRROR · {match_id or 'idle'}"
        else:
            mode_tag = "DRY RUN" if ex.get("dryRun", True) else "LIVE CLICKS"
            env_label = f"{mode_tag} · {match_id or 'ready'}"
        c.create_text(128, 18, anchor="w", text=env_label.upper(),
                      fill=BLUE, font=("Consolas", 9, "bold"))
        running = bool(self.state.get("running"))
        status = self.state.get("status", "idle")
        c.create_oval(w - 28, 13, w - 18, 23, fill=GREEN if running else RED,
                      outline="")
        c.create_text(w - 34, 18, anchor="e", text=str(status).upper(),
                      fill=GREEN if running else MUTED, font=("Consolas", 8))
        subtitle = (
            "SYNCED TO DASHBOARD SIMULATOR · READ ONLY"
            if env == "local-simulator-mirror"
            else "LOCAL C++ SIMULATOR · ALLOW-LISTED GUI SURFACE · NO OFFICIAL GAME INPUT"
        )
        c.create_text(16, 37, anchor="w", text=subtitle, fill=MUTED, font=("Consolas", 7))

        ax0, ay0, ax1, ay1 = arena_rect(w, h)
        c.create_rectangle(ax0, ay0, ax1, ay1, fill="#102a35", outline=LINE)
        # grid
        for i in range(1, 18):
            x = ax0 + (ax1 - ax0) * i / 18
            c.create_line(x, ay0, x, ay1, fill="#173b46")
        for i in range(1, 34):
            y = ay0 + (ay1 - ay0) * i / 34
            c.create_line(ax0, y, ax1, y, fill="#173b46")
        river = ay0 + (ay1 - ay0) * 16 / 34
        c.create_rectangle(ax0, river - 2, ax1, river + 2, fill="#1f6f93", outline="")
        c.create_text((ax0 + ax1) / 2, river, text="RIVER", fill="#a9e4f4",
                      font=("Consolas", 7))

        # towers and units from the server payload
        players = self.state.get("players") or []
        for player in players:
            for tower in player.get("towers", []):
                self.draw_tower(c, tower, ax0, ay0, ax1, ay1)
        for unit in self.state.get("units") or []:
            self.draw_unit(c, unit, ax0, ay0, ax1, ay1)

        decision = self.state.get("decision") or {}
        if decision and not decision.get("wait") and decision.get("x") is not None:
            tx, ty = float(decision["x"]), float(decision["y"])
            px = ax0 + (tx + 0.5) / 18 * (ax1 - ax0)
            py = ay1 - (ty + 0.5) / 34 * (ay1 - ay0)
            c.create_oval(px - 10, py - 10, px + 10, py + 10,
                          outline=GOLD, width=2)
            c.create_line(px - 15, py, px + 15, py, fill=GOLD)
            c.create_line(px, py - 15, px, py + 15, fill=GOLD)
            c.create_text(px + 14, py - 12, anchor="w", text="TARGET",
                          fill=GOLD, font=("Consolas", 7, "bold"))

        # Elixir + clock
        elixir = 0.0
        hand = []
        if players:
            elixir = float(players[0].get("elixir") or 0)
            hand = players[0].get("hand") or []
        y0 = ay1 + 14
        c.create_rectangle(ax0, y0, ax1, y0 + 12, fill="#172336", outline="")
        c.create_rectangle(ax0, y0, ax0 + (ax1 - ax0) * min(1, elixir / 10),
                           y0 + 12, fill="#b344e0", outline="")
        c.create_text(ax0 + 6, y0 + 6, anchor="w", text=f"ELIXIR {elixir:.1f}/10",
                      fill=TEXT, font=("Consolas", 8, "bold"))
        reg_ticks = int(self.state.get("regulationTicks") or 1800)
        cur_tick = int(self.state.get("tick") or 0)
        secs = max(0, int(round(max(0, reg_ticks - cur_tick) / 10.0)))
        timer = self.state.get("timer") or {"secondsRemaining": secs}
        c.create_text(ax1, y0 + 6, anchor="e",
                      text=f"{int(timer.get('secondsRemaining', secs)) // 60}:{int(timer.get('secondsRemaining', secs)) % 60:02d}",
                      fill=TEXT, font=("Consolas", 9, "bold"))

        # Four clickable card slots.
        slot_w = 0.175 * w
        slot_h = 0.095 * h
        cy = CARD_Y * h
        for i, cx in enumerate(x * w for x in CARD_XS):
            left, top = cx - slot_w / 2, cy - slot_h / 2
            is_target = decision.get("slot") == i and not decision.get("wait")
            c.create_rectangle(left, top, left + slot_w, top + slot_h,
                               fill="#1d2b44" if not is_target else "#3b3453",
                               outline=GOLD if is_target else LINE, width=2 if is_target else 1)
            card = hand[i] if i < len(hand) else {}
            c.create_text(cx, top + 14, text=str(card.get("name", "—"))[:12],
                          fill=TEXT, font=("Segoe UI", 8, "bold"))
            c.create_text(cx, top + 33, text=f"{float(card.get('cost', 0)):g}",
                          fill="#d9a8ff", font=("Consolas", 9, "bold"))
            c.create_text(cx, top + slot_h - 9, text=f"SLOT {i}",
                          fill=MUTED, font=("Consolas", 6))

        # Footer telemetry
        fy = min(h - 34, cy + slot_h / 2 + 10)
        c.create_text(16, fy, anchor="w",
                      text=f"TICK {self.state.get('tick', 0)}  ·  DECISIONS {(self.state.get('stats') or {}).get('decisions', 0)}  ·  DEPLOYED {(self.state.get('stats') or {}).get('deployments', 0)}",
                      fill=MUTED, font=("Consolas", 7))
        ex = self.state.get("execution") or {}
        c.create_text(16, fy + 14, anchor="w",
                      text=f"EXEC {(ex.get('backend') or '—')} · {'DRY RUN' if ex.get('dryRun') else 'LIVE CLICKS'} · {((ex.get('stats') or {}).get('successful', 0))} successful",
                      fill=GOLD if ex.get("dryRun") else GREEN, font=("Consolas", 7))
        clicked = self.last_click or self.state.get("lastClick")
        if clicked:
            label = (f"last click slot {clicked.get('slot')}" if clicked.get("slot") is not None
                     else f"last click tile {clicked.get('tile')}")
            c.create_text(w - 16, fy + 14, anchor="e", text=label,
                          fill=BLUE, font=("Consolas", 7))
        if self.last_error:
            c.create_text(w / 2, h - 8, text=self.last_error[:90], fill=RED,
                          font=("Consolas", 7))
        result = self.state.get("result")
        if result:
            c.create_text(w / 2, ay0 + 20, text=str(result), fill=GOLD,
                          font=("Segoe UI", 14, "bold"))
        self.draw_approval(c, w, h)
        self.root.after(66, self.redraw)

    def draw_approval(self, c, w, h):
        """Modal yes/no deployment prompt.  Nothing is clicked until it is answered."""
        pending = self._approval
        self._approval_buttons = {}
        if not pending:
            return
        bw, bh = min(w - 32, 460), 216
        x0, y0 = (w - bw) // 2, max(60, int(h * 0.30))
        c.create_rectangle(x0, y0, x0 + bw, y0 + bh, fill="#101a2b", outline=GOLD, width=2)
        c.create_text(x0 + bw / 2, y0 + 24, text="DEPLOY THIS PLAY?", fill=GOLD,
                      font=("Segoe UI", 13, "bold"))
        tile = pending.get("tile") or []
        where = (f"({float(tile[0]):.1f}, {float(tile[1]):.1f})" if len(tile) == 2 else "—")
        c.create_text(x0 + bw / 2, y0 + 56,
                      text=f"{pending.get('cardName') or 'card'}  →  {where}",
                      fill=TEXT, font=("Segoe UI", 11, "bold"))
        c.create_text(x0 + bw / 2, y0 + 82,
                      text=(f"slot {pending.get('slot')} · elixir {pending.get('elixir', 0.0)} · "
                            f"policy {100.0 * float(pending.get('probability') or 0.0):.1f}%"),
                      fill=MUTED, font=("Consolas", 8))
        btn_y0, btn_h = y0 + 104, 58
        yes = (x0 + 24, btn_y0, x0 + bw / 2 - 12, btn_y0 + btn_h)
        no = (x0 + bw / 2 + 12, btn_y0, x0 + bw - 24, btn_y0 + btn_h)
        for rect, label, color in ((yes, "YES  (Y)", GREEN), (no, "NO  (N)", RED)):
            c.create_rectangle(*rect, fill="#16233a", outline=color, width=2)
            c.create_text((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2,
                          text=label, fill=color, font=("Segoe UI", 11, "bold"))
        self._approval_buttons = {"yes": yes, "no": no}
        c.create_text(x0 + bw / 2, y0 + 182,
                      text=("ANSWER SENT" if self._approval_answered is not None
                            else "No click is sent until you answer · N declines and plays on"),
                      fill=MUTED, font=("Consolas", 7))

    def draw_tower(self, c, tower, ax0, ay0, ax1, ay1):
        x, y = float(tower.get("x", 9)), float(tower.get("y", 16))
        px = ax0 + (x + 0.5) / 18 * (ax1 - ax0)
        py = ay1 - (y + 0.5) / 34 * (ay1 - ay0)
        color = BLUE if int(tower.get("team", 0)) == 0 else RED
        c.create_rectangle(px - 10, py - 10, px + 10, py + 10,
                           fill="#26354a", outline=color, width=2)
        hp = float(tower.get("hp", 0))
        max_hp = max(1.0, float(tower.get("maxHp", 1)))
        c.create_rectangle(px - 10, py + 12, px + 10, py + 16,
                           fill="#251822", outline="")
        c.create_rectangle(px - 10, py + 12, px - 10 + 20 * max(0, min(1, hp / max_hp)),
                           py + 16, fill=color, outline="")

    def draw_unit(self, c, unit, ax0, ay0, ax1, ay1):
        x, y = float(unit.get("x", 0)), float(unit.get("y", 0))
        px = ax0 + (x + 0.5) / 18 * (ax1 - ax0)
        py = ay1 - (y + 0.5) / 34 * (ay1 - ay0)
        color = BLUE if int(unit.get("team", 0)) == 0 else RED
        c.create_oval(px - 7, py - 7, px + 7, py + 7, fill=color, outline="#dff0ff")
        c.create_text(px, py - 12, text=str(unit.get("name", ""))[:9],
                      fill="#dff0ff", font=("Consolas", 6))


def main():
    _set_dpi_awareness()
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8770")
    parser.add_argument("--token", default="")
    args = parser.parse_args()
    root = tk.Tk()
    surface = Surface(root, args.url, args.token)
    root.after(100, surface.register)
    root.mainloop()


if __name__ == "__main__":
    main()
