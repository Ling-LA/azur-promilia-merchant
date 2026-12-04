"""Visual controls for the native Chinese dashboard."""

from functools import lru_cache
import tkinter as tk

from PIL import Image, ImageDraw, ImageOps, ImageTk


PAPER = "#F1F5F9"
WHITE = "#FFFFFF"
INK = "#20334B"
SECONDARY = "#455E77"
MUTED = "#5B7087"
LINE = "#D5DFE9"
GREEN = "#256D79"
RAIL = "#152940"
RAIL_ACTIVE = "#2B4867"
BANNER = "#203A58"
MINT = "#B9D6E8"
GOLD = "#F3D395"
FOCUS = "#377AA4"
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
        "primary": (GOLD, "#3C321F", "#E6BE74"),
        "cream": (GOLD, "#3C321F", "#E6BE74"),
        "plain": ("#EAF0F6", INK, "#DAE7F2"),
        "rail": (RAIL_ACTIVE, "#F1F7FC", "#3A5B7B"),
        "stop": ("#FBEAE4", "#853B30", "#F3CFC5"),
    }
    bg, fg, active = palette[kind]
    control = tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=active,
        activeforeground=fg,
        disabledforeground="#69798B",
        bd=0,
        relief="flat",
        highlightthickness=1,
        highlightbackground=bg,
        highlightcolor=MINT if kind == "rail" else FOCUS,
        takefocus=True,
        cursor="hand2",
        font=font(13 if compact else 14, True),
        padx=10 if compact else 15,
        pady=5 if compact else 7,
    )
    # Windows applies activebackground on press. A border also marks hover.
    focus_color = MINT if kind == "rail" else FOCUS

    def outline(event):
        if str(control["state"]) != "disabled":
            border = (
                focus_color
                if event.type == tk.EventType.Enter
                else control["background"]
            )
            control.configure(highlightbackground=border)

    control.bind("<Enter>", outline)
    control.bind("<Leave>", outline)

    def invoke(_):
        control.invoke()
        return "break"

    control.bind("<Return>", invoke)
    return control


def card(parent, *, bg=WHITE):
    return tk.Frame(parent, bg=bg, highlightbackground=LINE, highlightthickness=1)


@lru_cache(maxsize=1)
def _horizon_art():
    """Original artwork for the right edge of the task banner."""
    size = (900, 360)
    sky = ImageOps.colorize(
        Image.linear_gradient("L").resize(size), "#203958", "#51799A"
    )
    draw = ImageDraw.Draw(sky)
    # A constellation and its orbit stay above the ridgeline.
    draw.arc((260, 50, 1080, 570), 192, 316, fill="#5C7898", width=2)
    constellation = [(331, 95), (403, 61), (493, 86), (530, 43), (618, 59)]
    draw.line(constellation, fill="#7493B0", width=2)
    for x, y in constellation:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#C2DEEB")
    for x, y, r in (
        (227, 143, 2),
        (290, 44, 3),
        (371, 177, 2),
        (462, 134, 2),
        (555, 111, 4),
        (652, 34, 2),
        (723, 88, 3),
        (816, 40, 3),
        (863, 94, 2),
        (791, 157, 2),
    ):
        draw.ellipse((x - r, y - r, x + r, y + r), fill="#BBDBE8")
    draw.polygon(
        (
            (403, 47),
            (406, 58),
            (416, 61),
            (406, 64),
            (403, 75),
            (400, 64),
            (390, 61),
            (400, 58),
        ),
        fill="#F5DCAB",
    )
    draw.ellipse((670, 88, 756, 174), fill="#E8CF9A")
    draw.arc((658, 76, 768, 186), 209, 332, fill="#B6B5A3", width=2)
    # Two distant faces of the same summit meet above a darker foreground.
    ridge = [
        (0, 306),
        (143, 280),
        (210, 291),
        (293, 239),
        (343, 251),
        (436, 183),
        (494, 218),
        (527, 208),
        (627, 138),
        (670, 168),
        (724, 132),
        (759, 145),
        (814, 98),
        (900, 164),
    ]
    draw.polygon([*ridge, (900, 360), (0, 360)], fill="#536F8C")
    draw.line(ridge, fill="#9CB0BD", width=2)
    draw.polygon(((627, 138), (608, 194), (563, 226), (579, 200)), fill="#738BA0")
    draw.polygon(((814, 98), (790, 154), (751, 182), (778, 139)), fill="#7C909F")
    ridge = [
        (0, 326),
        (171, 307),
        (257, 320),
        (350, 279),
        (400, 284),
        (519, 249),
        (567, 259),
        (671, 203),
        (713, 216),
        (796, 164),
        (850, 178),
        (900, 157),
    ]
    draw.polygon([*ridge, (900, 360), (0, 360)], fill="#385775")
    draw.line(ridge, fill="#6887A0", width=2)
    near = [
        (0, 345),
        (218, 327),
        (312, 338),
        (485, 301),
        (594, 319),
        (697, 285),
        (750, 287),
        (849, 238),
        (900, 245),
    ]
    draw.polygon([*near, (900, 360), (0, 360)], fill="#284560")
    return sky


class TaskBanner(tk.Frame):
    """Use as a normal frame. The landscape never contributes to its geometry."""

    def __init__(self, parent, **kw):
        if "background" not in kw:
            kw.setdefault("bg", BANNER)
        super().__init__(parent, **kw)
        self._landscape = tk.Label(
            self, bg=BANNER, bd=0, highlightthickness=0, takefocus=False
        )
        self._landscape.place(
            relx=1, y=0, relheight=1, anchor="ne", bordermode="outside"
        )
        self._size = None
        self._photo = None
        self.bind("<Configure>", self._resize_landscape, add="+")

    def _resize_landscape(self, event):
        width = max(1, min(int(event.width * 0.48), event.height * 3))
        size = (width, max(1, event.height))
        if size == self._size:
            return
        self._size = size
        image = ImageOps.fit(
            _horizon_art(), size, Image.Resampling.LANCZOS, centering=(0.75, 0.60)
        )
        # Crop to keep the moon circular, then fade the newly exposed left edge.
        fade = Image.linear_gradient("L").transpose(Image.Transpose.ROTATE_90)
        alpha = fade.point(lambda n: min(255, max(0, (n - 12) * 3))).resize(size)
        image = Image.composite(image, Image.new("RGB", size, self["bg"]), alpha)
        self._photo = ImageTk.PhotoImage(image, master=self)
        self._landscape.configure(image=self._photo)
        self._landscape.place_configure(width=width)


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
        # Open orbital ring with a four-point compass rose.
        draw.arc(
            (3 * scale, 3 * scale, 21 * scale, 21 * scale),
            105,
            241,
            fill=color,
            width=5,
        )
        draw.arc(
            (3 * scale, 3 * scale, 21 * scale, 21 * scale),
            280,
            416,
            fill=color,
            width=5,
        )
        draw.polygon(
            [
                (x * scale, y * scale)
                for x, y in (
                    (12, 1),
                    (14.2, 9.5),
                    (21, 12),
                    (14.2, 14),
                    (12, 23),
                    (9.8, 14.1),
                    (3, 12),
                    (9.8, 9.6),
                )
            ],
            fill=color,
        )
        draw.polygon(
            [
                (12 * scale, 8 * scale),
                (14 * scale, 12 * scale),
                (12 * scale, 16 * scale),
                (10 * scale, 12 * scale),
            ],
            fill=(0, 0, 0, 0),
        )
    elif name == "overview":
        rect(3, 3, 10, 12)
        rect(14, 3, 21, 8)
        rect(3, 16, 10, 21)
        rect(14, 12, 21, 21)
    elif name == "background":
        rect(2, 4, 22, 17)
        line((12, 17), (12, 20))
        line((7, 20), (17, 20))
    elif name == "orders":
        line((5, 3), (14, 3), (19, 8), (19, 21), (5, 21), (5, 3))
        line((14, 3), (14, 8), (19, 8))
        line((8, 12), (16, 12))
        line((8, 16), (14, 16))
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
            highlightcolor=FOCUS,
        )
        self.variable = variable
        self.hovered = False
        self.title = label(self, title, size=13)
        root = self.winfo_toplevel()
        if not hasattr(root, "_switch_images"):
            images = []
            for active in (False, True):
                image = Image.new("RGBA", (136, 76))
                draw = ImageDraw.Draw(image)
                draw.rounded_rectangle(
                    (2, 3, 133, 72),
                    radius=35,
                    fill=GREEN if active else "#D3DEE8",
                    outline=GREEN if active else "#8599AC",
                    width=4,
                )
                left = 71 if active else 11
                draw.ellipse((left, 11, left + 54, 65), fill=WHITE)
                if active:
                    draw.line(
                        ((left + 13, 38), (left + 23, 48), (left + 41, 28)),
                        fill=GREEN,
                        width=6,
                        joint="curve",
                    )
                else:
                    draw.line((left + 18, 38, left + 36, 38), fill=MUTED, width=5)
                images.append(
                    ImageTk.PhotoImage(
                        image.resize((34, 19), Image.Resampling.LANCZOS), master=root
                    )
                )
            root._switch_images = images
        self.images = root._switch_images
        self.track = tk.Label(self, bg=WHITE, bd=0, highlightthickness=0)
        self.track.pack(side="right", padx=(4, 9))
        self.title.pack(side="left", padx=(10, 0), pady=6)
        for widget in (self, self.title, self.track):
            widget.bind("<Button-1>", self.toggle)
            widget.bind("<Enter>", self._hover)
            widget.bind("<Leave>", self._hover)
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

    def _hover(self, event):
        inside = (
            self.winfo_rootx() <= event.x_root < self.winfo_rootx() + self.winfo_width()
            and self.winfo_rooty()
            <= event.y_root
            < self.winfo_rooty() + self.winfo_height()
        )
        if inside != self.hovered:
            self.hovered = inside
            self.redraw()

    def redraw(self, *_):
        active = bool(self.variable.get())
        bg = "#F2F7FA" if active else WHITE
        border = "#BBCFDB" if active else LINE
        if self.hovered:
            bg, border = "#EAF2F8", FOCUS
        self.configure(bg=bg, highlightbackground=border)
        self.title.configure(bg=bg)
        self.track.configure(bg=bg, image=self.images[active])
