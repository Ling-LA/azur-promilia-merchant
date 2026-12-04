"""Native searchable multi-selection controls for named game items."""

from contextlib import closing
import sqlite3
import tkinter as tk
from tkinter import ttk

from .gather_catalogue import CATALOGUE_MATERIALS, catalogue_names
from .item_names import split_names
from .sale_categories import SALE_CATALOGUE, sale_category
from .ui_widgets import GREEN, INK, LINE, MUTED, PAPER, WHITE, button, font, label
from .vision import ROOT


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
    extra = [name for name in verified if catalogue_names(name).isdisjoint(CATALOGUE_MATERIALS)]
    return (*CATALOGUE_MATERIALS, *extra)


def sale_choices(database=None):
    database = ROOT / "data/merchant.sqlite" if database is None else database
    names = set(SALE_CATALOGUE)
    if database.is_file():
        try:
            uri = database.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as db:
                names.update(
                    name.strip() for (name,) in db.execute(
                        "SELECT DISTINCT name FROM quotes WHERE price > 0"
                    ) if isinstance(name, str) and sale_category(name.strip())
                )
        except sqlite3.Error:
            pass
    return tuple(sorted(names))


class ChoiceField(tk.Frame):
    def __init__(
        self,
        parent,
        target,
        title,
        choices,
        *,
        require_selection=None,
        annotations=None,
        hint="",
        editable=False,
    ):
        super().__init__(parent, bg=WHITE)
        self.target, self.title, self.choices = target, title, choices
        self.require_selection = require_selection
        self.annotations, self.hint = annotations, hint
        self.dialog = None
        self.columnconfigure(0, weight=1)
        self.preview = tk.Entry(
            self,
            textvariable=target,
            state="normal" if editable else "readonly",
            bg=WHITE,
            readonlybackground="#F6F8FB",
            fg=INK,
            relief="flat",
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=GREEN,
            cursor="xterm" if editable else "hand2",
            font=font(14),
            width=4,
        )
        self.preview.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.choose = button(self, "选择", self.open, compact=True)
        self.choose.grid(row=0, column=1)
        if not editable:
            for sequence in ("<Button-1>", "<space>", "<Return>", "<Down>"):
                self.preview.bind(sequence, self.open)

    def open(self, _event=None):
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.lift()
        else:
            self.dialog = ChoiceDialog(
                self,
                self.target,
                self.title,
                self.choices(),
                self.require_selection,
                annotations=self.annotations,
                hint=self.hint,
            )
        return "break"


class ChoiceDialog(tk.Toplevel):
    def __init__(
        self,
        parent,
        target,
        title,
        choices,
        require_selection,
        *,
        annotations=None,
        hint="",
    ):
        super().__init__(parent)
        self.target, self.require_selection = target, require_selection
        self.title(title)
        self.transient(parent.winfo_toplevel())
        self.configure(bg=WHITE, padx=12, pady=10)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        self.selected = split_names(target.get())
        self.options = {}
        self.annotations = annotations or {}
        self.visible = []
        self.query = tk.StringVar(self)

        search = tk.Frame(self, bg=WHITE)
        search.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        label(search, "筛选名称", size=12, color=MUTED).pack(side="left", padx=(0, 6))
        self.search = tk.Entry(search, textvariable=self.query, font=font(14), width=10)
        self.search.pack(side="left", fill="x", expand=True, ipady=3)
        self.search.bind("<Down>", lambda _: self.move_focus(None, 1))
        self.search.bind("<Return>", self.commit)
        self.bind("<Control-f>", lambda _: self.search.focus_set() or "break")

        head = tk.Frame(self, bg=WHITE)
        head.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        self.count = tk.StringVar(self)
        label(head, textvariable=self.count, size=13, color=MUTED).pack(side="left")
        self.clear = button(head, "清空", lambda: self.mark_all(False), compact=True)
        self.clear.pack(side="right")
        self.all = button(head, "全选", lambda: self.mark_all(True), compact=True)
        self.all.pack(side="right", padx=5)

        frame = tk.Frame(self, bg=WHITE, highlightbackground=LINE, highlightthickness=1)
        frame.grid(row=2, column=0, sticky="nsew")
        self.canvas = tk.Canvas(
            frame, bg=WHITE, bd=0, highlightthickness=0, width=1, height=1
        )
        bar = ttk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set, yscrollincrement=1)
        bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.rows = tk.Frame(self.canvas, bg=WHITE)
        self.rows.columnconfigure(0, weight=1)
        self.empty = label(self.rows, "没有匹配的名称", size=13, color=MUTED)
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
        custom.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        label(custom, "自定义名称", size=12, color=MUTED).pack(side="left", padx=(0, 6))
        self.input = tk.Entry(custom, font=font(14), width=8, relief="solid", bd=1)
        self.input.pack(side="left", expand=True, fill="x", ipady=4)
        self.input.bind("<Return>", self.add_custom)
        button(custom, "添加", self.add_custom, compact=True).pack(
            side="right", padx=(6, 0)
        )
        if hint:
            label(self, hint, size=12, color=MUTED).grid(
                row=4, column=0, sticky="w", pady=(7, 0)
            )
        foot = tk.Frame(self, bg=WHITE)
        foot.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        self.message = tk.StringVar(self)
        label(foot, textvariable=self.message, size=12, color=MUTED).pack(side="left")
        self.apply = button(foot, "确定", self.commit, kind="primary", compact=True)
        self.apply.pack(side="right")
        button(foot, "取消", self.destroy, compact=True).pack(side="right", padx=5)
        self.bind("<Escape>", lambda _: self.destroy())
        self.query.trace_add("write", self.filter_options)
        self.filter_options()
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        width, height = min(436, sw - 32), min(510, sh - 80)
        x = max(0, min(parent.winfo_rootx(), sw - width - 12))
        y = max(0, min(parent.winfo_rooty() + parent.winfo_height(), sh - height - 56))
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.grab_set()
        if self.options:
            next(iter(self.options.values()))[1].focus_set()

    def add_option(self, name, checked):
        var = tk.BooleanVar(self, checked)
        annotation = self.annotations.get(name)
        box = tk.Checkbutton(
            self.rows,
            text=f"{name}（{annotation}）" if annotation else name,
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
        box.grid(row=len(self.options), column=0, sticky="ew")
        self.options[name] = var, box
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
        if self.visible:
            index = self.visible.index(name) + delta if name in self.visible else 0
            name = self.visible[max(0, min(index, len(self.visible) - 1))]
            self.options[name][1].focus_set()
        return "break"

    def filter_options(self, *_):
        query = self.query.get().strip().casefold()
        self.visible = []
        for name, (_, box) in self.options.items():
            if (
                query in name.casefold()
                or query in self.annotations.get(name, "").casefold()
            ):
                self.visible.append(name)
                box.grid()
            else:
                box.grid_remove()
        if self.visible:
            self.empty.grid_remove()
        else:
            self.empty.grid(row=0, column=0, sticky="w", padx=6, pady=8)
        state = "normal" if self.visible else "disabled"
        self.all.configure(text="全选匹配项" if query else "全选", state=state)
        self.clear.configure(text="取消匹配项" if query else "清空", state=state)
        self.canvas.yview_moveto(0)
        self.message.set("")
        self.update_count()

    def update_count(self):
        count = f"已选 {len(self.selected)} 项"
        if self.query.get().strip():
            count += f" · 匹配 {len(self.visible)} 项"
        self.count.set(count)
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
        if enabled:
            self.selected = list(dict.fromkeys((*self.selected, *self.visible)))
        else:
            removed = set(self.visible)
            self.selected = [name for name in self.selected if name not in removed]
        for name in self.visible:
            self.options[name][0].set(enabled)
        self.message.set("")
        self.update_count()

    def add_custom(self, _event=None):
        names = split_names(self.input.get())
        for name in names:
            if name not in self.options:
                self.add_option(name, True)
            self.options[name][0].set(True)
            if name not in self.selected:
                self.selected.append(name)
        self.input.delete(0, "end")
        if names:
            self.filter_options()
        return "break"

    def commit(self, _event=None):
        self.add_custom()
        if self.require_selection and self.require_selection() and not self.selected:
            self.message.set("请至少选择一种食谱")
            return "break"
        self.target.set("，".join(self.selected))
        self.destroy()
        return "break"
