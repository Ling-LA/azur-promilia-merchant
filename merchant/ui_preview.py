"""Dashboard page for watching the game's client area without activating it."""

from datetime import datetime
import ctypes as ct
from ctypes import wintypes as wt
import tkinter as tk

from PIL import Image, ImageTk

from .background_display import restore_game_behind
from .background_preview import BackgroundPreview, DwmProjection
from .ui_widgets import GREEN, MINT, RAIL, SECONDARY, WHITE, Switch, button, font, label
from .window import Stopped, user32


def projection_area(canvas):
    source = wt.HWND(canvas.winfo_id())
    destination = user32.GetAncestor(source, 2)  # GA_ROOT
    origin = wt.POINT()
    user32.MapWindowPoints(source, wt.HWND(destination), ct.byref(origin), 1)
    return destination, (
        origin.x, origin.y,
        origin.x + canvas.winfo_width(), origin.y + canvas.winfo_height(),
    )


class GamePreviewPage(tk.Frame):
    def __init__(self, parent, background_switch, background_action, background_note):
        super().__init__(parent, bg=WHITE)
        self.feed = None
        self.projection = None
        self.sample = None
        self.photo = None
        self.timer = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        heading = tk.Frame(self, bg=WHITE)
        heading.grid(row=0, column=0, sticky="ew", padx=13, pady=(7, 5))
        label(heading, "游戏投影", size=16, bold=True).pack(side="left")
        self.stamp = label(heading, "", color=SECONDARY, size=12)
        self.stamp.pack(side="left", padx=10)
        self.session_switch = Switch(heading, "", background_switch)
        self.session_switch.title.configure(textvariable=background_action)
        self.session_switch.pack(side="right")
        self.canvas = tk.Canvas(self, width=1, height=138, bg=RAIL, highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=13)
        self.hint = label(
            self, textvariable=background_note, color=SECONDARY, size=11, justify="left", wraplength=480,
        )
        self.hint.grid(row=2, column=0, sticky="ew", padx=13, pady=(4, 7))
        self.picture = self.canvas.create_image(0, 0)
        self.message = self.canvas.create_text(0, 0, fill=MINT, font=font(14), justify="center")
        self.action = button(self.canvas, "", self.reconnect, compact=True)
        self.action_item = self.canvas.create_window(0, 0, window=self.action, state="hidden")
        self.bind("<Map>", self.on_map, add="+")
        self.bind("<Unmap>", self.on_unmap, add="+")
        self.bind("<Destroy>", self.on_unmap, add="+")
        self.canvas.bind("<Configure>", self.redraw, add="+")

    def on_map(self, event):
        if event.widget is self and self.projection is None:
            self.projection = DwmProjection()
            self.refresh()

    def on_unmap(self, event):
        if event.widget is self:
            self.stop_feed()

    def stop_feed(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        if self.feed is not None:
            self.feed.close()
            self.feed = None
        if self.projection is not None:
            self.projection.close()
            self.projection = None
        self.sample = self.photo = None

    def refresh(self):
        self.timer = None
        if self.projection is None:
            return
        sample = self.projection.show(*projection_area(self.canvas))
        if sample.state == "unavailable" and self.projection.binding:
            if self.feed is None:
                hwnd, pid = self.projection.binding
                self.feed = BackgroundPreview(hwnd=hwnd, pid=pid)
            sample = self.feed.poll()
        elif self.feed is not None:
            self.feed.close()
            self.feed = None
        if (self.sample is None or self.sample.state != sample.state
                or self.sample.detail != sample.detail or self.sample.image is not sample.image
                or self.sample.game_tucked != sample.game_tucked):
            self.sample = sample
            live = sample.state == "live"
            caption = "实时投影" if live else "等待画面"
            if sample.image is not None:
                caption = f"最近画面  {datetime.now():%H:%M:%S}"
            if live and sample.game_tucked is True:
                caption += " · 游戏已收起"
            elif live and sample.game_tucked is None:
                caption += " · 收起状态待确认"
            self.stamp.configure(
                text=caption,
                fg=GREEN if live else SECONDARY,
            )
            self.redraw()
        self.timer = self.after(180, self.refresh)

    def redraw(self, event=None):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if event is not None and w > 1:
            self.hint.configure(wraplength=w)
        if self.sample is None or w < 2 or h < 2:
            return
        self.canvas.coords(self.picture, w / 2, h / 2)
        if self.sample.state == "live":
            image = self.sample.image
            if image is not None:
                scale = min(w / image.width, h / image.height, 1)
                size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                if size != image.size:
                    image = image.resize(size, Image.Resampling.BILINEAR)
                self.photo = ImageTk.PhotoImage(image, master=self.canvas)
            else:
                self.photo = None  # DWM composites the live game directly into the panel.
            self.canvas.itemconfigure(self.picture, image=self.photo or "")
            self.canvas.itemconfigure(self.message, text="")
            self.canvas.itemconfigure(self.action_item, state="hidden")
            return

        self.canvas.itemconfigure(self.picture, image="")
        self.photo = None
        control = self.sample.state == "minimized" or (
            self.sample.state == "closed" and self.projection is not None and self.projection.binding
        )
        self.canvas.coords(self.message, w / 2, h / 2 - (18 if control else 0))
        self.canvas.itemconfigure(self.message, text=self.sample.detail, width=max(1, w - 30))
        if control:
            self.action.configure(text="在后台还原游戏" if self.sample.state == "minimized" else "重新连接")
            self.canvas.coords(self.action_item, w / 2, h / 2 + 19)
        self.canvas.itemconfigure(self.action_item, state="normal" if control else "hidden")

    def reconnect(self):
        if self.projection is None or self.sample is None:
            return
        if self.sample.state == "minimized" and self.projection.binding:
            try:
                restore_game_behind(*self.projection.binding)
            except (OSError, Stopped) as error:
                self.stamp.configure(text=str(error), fg=SECONDARY)
            return
        self.stop_feed()
        self.projection = DwmProjection()
        self.refresh()
