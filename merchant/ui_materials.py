"""Native multi-selection controls for gathering and cooking."""

from contextlib import closing
import sqlite3
import tkinter as tk
from tkinter import ttk

from .ui_widgets import GREEN, INK, LINE, MUTED, PAPER, WHITE, button, font, label
from .vision import ROOT


# Names visible in the berry and building-material pages of the game catalogue.
CATALOGUE_MATERIALS = (
    "月麻",
    "硬木",
    "软木",
    "红果",
    "斑红菇",
    "镜铁矿",
    "闪硝矿",
    "清月果",
    "苦阳果",
    "桃荔子",
    "汁石",
    "赤化汁石",
    "空铁矿",
    "坚岩",
    "云棉",
    "闪锡矿",
    "尘石",
    "苍火黄矿",
    "焰光石原石",
    "细碎的星结之辉",
    "纤维",
)


def material_choices(database=None):
    database = ROOT / "data/merchant.sqlite" if database is None else database
    verified = []
    if database.is_file():
        try:
            uri = database.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as db:
                verified = [
                    name
                    for (name,) in db.execute(
                        "SELECT DISTINCT json_extract(payload, '$.item') AS name FROM actions "
                        "WHERE kind='field_gather' AND status='verified' AND json_valid(payload) "
                        "ORDER BY name"
                    )
                    if isinstance(name, str) and name.strip()
                ]
        except sqlite3.Error:
            pass
    return tuple(dict.fromkeys((*CATALOGUE_MATERIALS, *verified)))


def split_names(value):
    return list(
        dict.fromkeys(
            name.strip() for name in value.replace("，", ",").split(",") if name.strip()
        )
    )


class ChoiceField(tk.Frame):
    def __init__(self, parent, target, title, choices, *, require_selection=None):
        super().__init__(parent, bg=WHITE)
        self.target, self.title, self.choices = target, title, choices
        self.require_selection = require_selection
        self.dialog = None
        self.columnconfigure(0, weight=1)
        self.preview = tk.Entry(
            self,
            textvariable=target,
            state="readonly",
            readonlybackground="#F6F8FB",
            fg=INK,
            relief="flat",
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=GREEN,
            cursor="hand2",
            font=font(14),
            width=4,
        )
        self.preview.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.choose = button(self, "选择", self.open, compact=True)
        self.choose.grid(row=0, column=1)
        for sequence in ("<Button-1>", "<space>", "<Return>", "<Down>"):
            self.preview.bind(sequence, self.open)

    def open(self, _event=None):
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.lift()
        else:
            self.dialog = ChoiceDialog(
                self, self.target, self.title, self.choices(), self.require_selection
            )
        return "break"


class ChoiceDialog(tk.Toplevel):
    def __init__(self, parent, target, title, choices, require_selection):
        super().__init__(parent)
        self.target, self.require_selection = target, require_selection
        self.title(title)
        self.transient(parent.winfo_toplevel())
        self.configure(bg=WHITE, padx=12, pady=10)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.selected = split_names(target.get())
        self.options = {}

        head = tk.Frame(self, bg=WHITE)
        head.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.count = tk.StringVar(self)
        label(head, textvariable=self.count, size=13, color=MUTED).pack(side="left")
        self.clear = button(head, "清空", lambda: self.mark_all(False), compact=True)
        self.clear.pack(side="right")
        self.all = button(head, "全选", lambda: self.mark_all(True), compact=True)
        self.all.pack(side="right", padx=5)

        frame = tk.Frame(self, bg=WHITE, highlightbackground=LINE, highlightthickness=1)
        frame.grid(row=1, column=0, sticky="nsew")
        self.canvas = tk.Canvas(
            frame, bg=WHITE, bd=0, highlightthickness=0, width=1, height=1
        )
        bar = ttk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set, yscrollincrement=1)
        bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.rows = tk.Frame(self.canvas, bg=WHITE)
        window = self.canvas.create_window(0, 0, window=self.rows, anchor="nw")
        self.rows.bind(
            "<Configure>",
            lambda _: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.bind(
            "<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width)
        )
        self.bind("<MouseWheel>", self.scroll)
        for name in dict.fromkeys((*self.selected, *choices)):
            self.add_option(name, name in self.selected)

        custom = tk.Frame(self, bg=WHITE)
        custom.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        label(custom, "自定义名称", size=12, color=MUTED).pack(side="left", padx=(0, 6))
        self.input = tk.Entry(custom, font=font(14), width=8, relief="solid", bd=1)
        self.input.pack(side="left", expand=True, fill="x", ipady=4)
        self.input.bind("<Return>", self.add_custom)
        button(custom, "添加", self.add_custom, compact=True).pack(
            side="right", padx=(6, 0)
        )
        foot = tk.Frame(self, bg=WHITE)
        foot.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.message = tk.StringVar(self)
        label(foot, textvariable=self.message, size=12, color=MUTED).pack(side="left")
        self.apply = button(foot, "确定", self.commit, kind="primary", compact=True)
        self.apply.pack(side="right")
        button(foot, "取消", self.destroy, compact=True).pack(side="right", padx=5)
        self.bind("<Escape>", lambda _: self.destroy())
        self.update_count()
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        width, height = min(408, sw - 32), min(460, sh - 80)
        x = max(0, min(parent.winfo_rootx(), sw - width - 12))
        y = max(0, min(parent.winfo_rooty() + parent.winfo_height(), sh - height - 56))
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.grab_set()
        if self.options:
            next(iter(self.options.values()))[1].focus_set()

    def add_option(self, name, checked):
        var = tk.BooleanVar(self, checked)
        box = tk.Checkbutton(
            self.rows,
            text=name,
            variable=var,
            command=lambda: self.toggle(name),
            bg=WHITE,
            activebackground=PAPER,
            selectcolor=WHITE,
            fg=INK,
            anchor="w",
            font=font(14),
            padx=5,
            pady=3,
            cursor="hand2",
            highlightcolor=GREEN,
        )
        self.options[name] = var, box
        box.pack(fill="x")
        box.bind("<FocusIn>", lambda _: self.reveal(box))
        box.bind("<Return>", self.commit)
        for key, delta in (("Up", -1), ("Down", 1)):
            box.bind(f"<{key}>", lambda _, d=delta: self.move_focus(name, d))

    def scroll(self, event):
        if event.delta:
            pixels = round(-event.delta * 0.4) or (-1 if event.delta > 0 else 1)
            self.canvas.yview_scroll(pixels, "units")
        return "break"

    def reveal(self, box):
        top, bottom = (
            self.canvas.canvasy(0),
            self.canvas.canvasy(self.canvas.winfo_height()),
        )
        y, h = box.winfo_y(), box.winfo_height()
        if y < top or y + h > bottom:
            pos = y if y < top else y + h - self.canvas.winfo_height()
            self.canvas.yview_moveto(max(0, pos) / max(1, self.rows.winfo_height()))

    def move_focus(self, name, delta):
        names = list(self.options)
        index = max(0, min(names.index(name) + delta, len(names) - 1))
        self.options[names[index]][1].focus_set()
        return "break"

    def update_count(self):
        self.count.set(f"已选 {len(self.selected)} 项")
        if (
            not self.selected
            and self.require_selection
            and not self.require_selection()
        ):
            self.message.set("将从现场可用食谱中选择")

    def toggle(self, name):
        if self.options[name][0].get():
            self.selected.append(name)
        else:
            self.selected.remove(name)
        self.message.set("")
        self.update_count()

    def mark_all(self, enabled):
        self.selected = (
            list(dict.fromkeys((*self.selected, *self.options))) if enabled else []
        )
        for var, _ in self.options.values():
            var.set(enabled)
        self.message.set("")
        self.update_count()

    def add_custom(self, _event=None):
        for name in split_names(self.input.get()):
            if name not in self.options:
                self.add_option(name, True)
            self.options[name][0].set(True)
            if name not in self.selected:
                self.selected.append(name)
        self.input.delete(0, "end")
        self.message.set("")
        self.update_count()
        return "break"

    def commit(self, _event=None):
        self.add_custom()
        if self.require_selection and self.require_selection() and not self.selected:
            self.message.set("请至少选择一种食谱")
            return "break"
        self.target.set("，".join(self.selected))
        self.destroy()
        return "break"
