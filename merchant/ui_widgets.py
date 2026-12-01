"""Visual controls for the native Chinese dashboard."""

import tkinter as tk

from PIL import Image, ImageDraw, ImageTk


PAPER = "#F2F4EF"
WHITE = "#FFFFFF"
INK = "#182E28"
SECONDARY = "#536960"
MUTED = "#667A70"
LINE = "#DBE3DA"
GREEN = "#22674F"
RAIL = "#173A31"
RAIL_ACTIVE = "#2B5144"
MINT = "#BFDEC7"
GOLD = "#F5D99C"
FONT = "Microsoft YaHei UI"


def font(size, bold=False):
    return (FONT, -size, "bold" if bold else "normal")


def label(parent, text="", *, size=14, color=INK, bg=WHITE, bold=False, **kw):
    return tk.Label(
        parent,
        text=text,
        fg=color,
        bg=bg,
        font=font(size, bold),
        bd=0,
        highlightthickness=0,
        anchor="w",
        **kw,
    )


def button(parent, text, command, *, kind="plain", compact=False):
    palette = {
        "primary": (GREEN, WHITE, "#18513D"),
        "cream": (GOLD, "#273E31", "#E6C47D"),
        "plain": ("#EAF0E9", INK, "#DCE7DD"),
        "rail": (RAIL_ACTIVE, "#E5F0E6", "#396454"),
        "stop": ("#F4E8E4", "#934436", "#ECD6CE"),
    }
    bg, fg, active = palette[kind]
    return tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=active,
        activeforeground=fg,
        disabledforeground="#8B9991",
        bd=0,
        relief="flat",
        highlightthickness=1,
        highlightbackground=bg,
        highlightcolor="#65A17D",
        cursor="hand2",
        font=font(13 if compact else 14, True),
        padx=10 if compact else 15,
        pady=5 if compact else 7,
    )


def card(parent, *, bg=WHITE):
    return tk.Frame(parent, bg=bg, highlightbackground=LINE, highlightthickness=1)


def icon(root, name, size, color):
    """Draw compact app and navigation symbols with antialiased strokes."""
    scale = 4
    im = Image.new("RGBA", (24 * scale, 24 * scale))
    draw = ImageDraw.Draw(im)

    def line(*points):
        draw.line(
            [(x * scale, y * scale) for x, y in points],
            fill=color,
            width=6,
            joint="curve",
        )

    def rect(x, y, r, b):
        draw.rounded_rectangle(
            (x * scale, y * scale, r * scale, b * scale),
            radius=scale,
            outline=color,
            width=6,
        )

    if name == "brand":
        line((2, 8), (12, 3), (22, 8), (12, 13), (2, 8))
        line((2, 8), (2, 17), (12, 22), (22, 17), (22, 8))
        line((12, 13), (12, 22))
        line((7, 5.5), (17, 10.5), (17, 14))
    elif name == "overview":
        for x, y in ((3, 3), (13, 3), (3, 13), (13, 13)):
            rect(x, y, x + 7, y + 7)
    elif name == "orders":
        rect(5, 3, 19, 21)
        for y in (8, 12, 16):
            line((8, y), (16, y))
    elif name == "field":
        line((3, 19), (10, 7), (16, 19), (3, 19))
        line((13, 13), (16, 9), (22, 19), (16, 19))
        line((7, 12), (9, 13), (11, 11), (13, 12))
    elif name == "market":
        line((3, 10), (5, 4), (19, 4), (21, 10), (3, 10))
        line((5, 11), (5, 20), (19, 20), (19, 11))
        line((9, 4), (8, 10))
        line((15, 4), (16, 10))
        line((11, 20), (11, 15), (15, 15), (15, 20))
    elif name == "home":
        line((2, 11), (12, 3), (22, 11))
        line((5, 10), (5, 20), (19, 20), (19, 10))
        line((10, 20), (10, 14), (14, 14), (14, 20))
    return ImageTk.PhotoImage(
        im.resize((size, size), Image.Resampling.LANCZOS), master=root
    )


class Switch(tk.Frame):
    """A focusable setting row with a switch that also shows its position."""

    def __init__(self, parent, title, variable):
        super().__init__(
            parent,
            bg=WHITE,
            takefocus=1,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=GREEN,
        )
        self.variable = variable
        self.title = label(self, title, size=13)
        self.title.pack(side="left", padx=(10, 0), pady=6)
        root = self.winfo_toplevel()
        if not hasattr(root, "_switch_images"):
            images = []
            for active in (False, True):
                image = Image.new("RGBA", (128, 72))
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle(
                    (2, 4, 125, 67), radius=31, fill=GREEN if active else "#9CAAA1"
                )
                left = 65 if active else 14
                draw.ellipse((left, 13, left + 44, 57), fill=WHITE)
                images.append(
                    ImageTk.PhotoImage(
                        image.resize((32, 18), Image.Resampling.LANCZOS), master=root
                    )
                )
            root._switch_images = images
        self.images = root._switch_images
        self.track = tk.Label(self, bg=WHITE, bd=0, highlightthickness=0)
        self.track.pack(side="right", padx=(4, 9))
        for widget in (self, self.title, self.track):
            widget.bind("<Button-1>", self.toggle)
        self.bind("<space>", self.toggle)
        self.bind("<Return>", self.toggle)
        self.watch = variable.trace_add("write", self.redraw)
        self.bind("<Destroy>", self.destroyed, add="+")
        self.redraw()

    def destroyed(self, event):
        if event.widget == self:
            self.variable.trace_remove("write", self.watch)

    def toggle(self, event=None):
        self.focus_set()
        self.variable.set(not self.variable.get())
        return "break"

    def redraw(self, *_):
        self.track.configure(image=self.images[self.variable.get()])
