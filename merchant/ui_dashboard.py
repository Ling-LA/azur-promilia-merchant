from datetime import datetime
import tkinter as tk
from tkinter import ttk

from .ui_widgets import (
    GOLD,
    GREEN,
    INK,
    LINE,
    MINT,
    MUTED,
    PAPER,
    RAIL,
    RAIL_ACTIVE,
    SECONDARY,
    WHITE,
    Switch,
    button,
    card,
    font,
    icon,
    label,
)


PAGES = {
    "overview": "值守总览",
    "orders": "订单与制作",
    "field": "野外采集",
    "market": "货品出售",
    "home": "家园后勤",
}
OPTIONS = {
    "daily_orders": "处理并提交订单",
    "auto_refresh": "刷新低奖励订单",
    "auto_craft": "制作订单材料",
    "auto_field_supply": "订单缺料时采集",
    "daily_sell": "按行情出售",
    "daily_building": "收取建筑产出",
    "daily_ranch": "收取牧场产出",
    "daily_labor_dispatch": "填补劳作派遣",
    "daily_ranch_dispatch": "填补牧场派遣",
    "daily_food": "制作并补充餐桌",
}
COMMANDS = {
    "watch": "每日驻留",
    "run": "完整日常",
    "orders": "处理订单",
    "refresh": "仅刷新订单",
    "produce": "制作所选材料",
    "gather": "野外采集",
    "approach": "接近首个目标",
    "scan": "扫描行情",
    "sell": "按条件出售",
    "cook": "制作食物",
    "feed": "添加已有食物",
    "kitchen-day": "制作并补桌",
    "collect-buildings": "收取建筑篮子",
    "collect-ranch": "收取牧场篮子",
    "dispatch": "填满奇波派遣",
    "pending": "查看待核对流水",
}
FIELDS = {
    "high_order_reward": "保留订单最低奖励",
    "daily_refresh_limit": "每日最多刷新次数",
    "minimum_rise_percent": "最低涨幅（%）",
    "minimum_stack_income": "每组最低收入",
    "history_days": "行情比较天数",
    "food_batch": "手动制作份数",
    "food_target_satiety": "低于 1000 时补至",
}


class Dashboard:
    def __init__(self, root, cfg):
        self.root = root
        root.title("家园行商 · 蓝色星原")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1170, sw - 44)}x{min(780, sh - 88)}")
        root.minsize(min(900, sw - 44), min(625, sh - 88))
        root.configure(bg=PAPER)
        root.rowconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)

        def string(value):
            return tk.StringVar(root, value=str(value))

        self.vars = {key: string(cfg[key]) for key in FIELDS}
        self.switches = {
            key: tk.BooleanVar(
                root,
                cfg.get(
                    key,
                    cfg.get("daily_dispatch", True)
                    if key in {"daily_labor_dispatch", "daily_ranch_dispatch"}
                    else True,
                ),
            )
            for key in OPTIONS
        }
        self.targets = string(cfg.get("gather_targets", "月麻"))
        self.count = string(cfg.get("gather_nodes", 1))
        self.flight = tk.BooleanVar(root, cfg.get("gather_flight", True))
        self.minimize = tk.BooleanVar(root, cfg.get("ui_minimize_on_start", True))
        self.only = string(cfg.get("sale_only", ""))
        self.food = string(cfg.get("food_recipe", "惊奇爆谷"))
        self.slot, self.need, self.batch = (string(1) for _ in range(3))
        self.task_name, self.stage = string("等待启动"), string("空闲")
        self.elapsed, self.next_check = string("—"), string("—")
        self.task_detail = string("")
        self.badge, self.status = string("空闲"), string("设置已保存")
        self.page_name, self.date, self.enabled = string(""), string(""), string("")
        self.follow = tk.BooleanVar(root, True)
        self.page = ""
        self.busy = False
        self.actions = []
        self.icons = {k: icon(root, k, 19, MINT) for k in PAGES}
        self.app_icon = icon(root, "brand", 36, GOLD)
        root.iconphoto(True, self.app_icon)
        self.build_sidebar()
        self.build_main()
        self.select_page("overview")
        self.set_busy(False)
        self.show_date()
        self.update_options()
        for value in (
            *self.vars.values(),
            *self.switches.values(),
            self.targets,
            self.count,
            self.flight,
            self.minimize,
            self.only,
            self.food,
        ):
            value.trace_add("write", self.changed)

    def build_sidebar(self):
        rail = tk.Frame(self.root, width=178, bg=RAIL)
        rail.grid(row=0, column=0, sticky="nsew")
        rail.grid_propagate(False)
        rail.columnconfigure(0, weight=1)
        rail.rowconfigure(3, weight=1)
        brand = tk.Frame(rail, bg=RAIL)
        brand.grid(row=0, sticky="ew", padx=18, pady=(27, 24))
        tk.Label(brand, image=self.app_icon, bg=RAIL, bd=0).pack(side="left")
        title = tk.Frame(brand, bg=RAIL)
        title.pack(side="left", padx=(7, 0))
        label(title, "蓝色星原", bg=RAIL, color=MINT, size=11).pack(anchor="w")
        label(title, "家园行商", bg=RAIL, color=WHITE, size=21, bold=True).pack(
            anchor="w"
        )
        tk.Frame(rail, bg="#37564A", height=1).grid(row=1, sticky="ew", padx=16)
        nav = tk.Frame(rail, bg=RAIL)
        nav.grid(row=2, sticky="ew", padx=9, pady=(17, 0))
        self.nav_buttons = {}
        for key, name in PAGES.items():
            btn = tk.Button(
                nav,
                text=name,
                image=self.icons[key],
                compound="left",
                anchor="w",
                padx=15,
                pady=9,
                font=font(15, True),
                bd=0,
                relief="flat",
                cursor="hand2",
                highlightthickness=1,
                highlightcolor=MINT,
                bg=RAIL,
                fg="#CEE1D1",
                activebackground=RAIL_ACTIVE,
                activeforeground=WHITE,
                command=lambda key=key: self.select_page(key),
            )
            btn.configure(text="  " + name)
            btn.pack(fill="x", pady=2)
            self.nav_buttons[key] = btn
        footer = tk.Frame(rail, bg=RAIL)
        footer.grid(row=4, sticky="ew", padx=15, pady=(12, 18))
        button(footer, "保存设置", self.save, kind="rail").pack(fill="x")
        label(footer, textvariable=self.status, bg=RAIL, color=MINT, size=12).pack(
            anchor="center", pady=(8, 0)
        )

    def build_main(self):
        main = tk.Frame(self.root, bg=PAPER)
        main.grid(row=0, column=1, sticky="nsew", padx=22, pady=(16, 17))
        main.columnconfigure(0, weight=1)
        main.rowconfigure(3, weight=1)
        header = tk.Frame(main, bg=PAPER)
        header.grid(row=0, sticky="ew", pady=(0, 12))
        label(header, textvariable=self.page_name, bg=PAPER, size=26, bold=True).pack(
            side="left"
        )
        label(header, textvariable=self.date, bg=PAPER, color=SECONDARY, size=12).pack(
            side="right", pady=(6, 0)
        )

        hero = tk.Frame(main, bg="#234639", padx=18, pady=14)
        hero.grid(row=1, sticky="ew")
        hero.columnconfigure(0, weight=1)
        title = tk.Frame(hero, bg="#234639")
        title.grid(row=0, column=0, sticky="w")
        label(title, "当前任务", size=12, color=MINT, bg="#234639").pack(side="left")
        self.state_label = label(
            title,
            textvariable=self.badge,
            size=11,
            bg="#385E49",
            color="#D9F2D4",
            padx=7,
            pady=1,
        )
        self.state_label.pack(side="left", padx=(9, 0))
        label(
            hero,
            textvariable=self.task_name,
            size=25,
            color=WHITE,
            bg="#234639",
            bold=True,
        ).grid(row=1, column=0, sticky="w", pady=(3, 1))
        controls = tk.Frame(hero, bg="#234639")
        controls.grid(row=0, column=1, rowspan=2, sticky="e")
        self.watch = button(
            controls, "启动每日驻留", lambda: self.start("watch"), kind="cream"
        )
        self.watch.grid(row=0, column=1, padx=(6, 0))
        self.once = button(controls, "执行一次", lambda: self.start("run"), kind="rail")
        self.once.grid(row=0, column=0)
        self.stop = button(controls, "停止任务  F8", self.cancel, kind="stop")
        self.stop.grid(row=0, column=1)
        metrics = tk.Frame(hero, bg="#234639")
        metrics.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        for col, (title, var) in enumerate(
            (
                ("当前阶段", self.stage),
                ("运行时长", self.elapsed),
                ("下次检查", self.next_check),
            )
        ):
            if col:
                tk.Frame(metrics, width=1, height=14, bg="#557060").pack(
                    side="left", padx=12
                )
            label(metrics, title, size=12, color=MINT, bg="#234639").pack(side="left")
            label(metrics, textvariable=var, size=13, color=WHITE, bg="#234639").pack(
                side="left", padx=(5, 0)
            )
        self.progress_line = label(
            hero, textvariable=self.task_detail, size=12, color="#D5E6D9", bg="#234639"
        )
        self.progress_line.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.progress_line.grid_remove()

        self.body = card(main)
        self.body.grid(row=2, sticky="ew", pady=(12, 12))
        logs = card(main)
        logs.grid(row=3, sticky="nsew")
        logs.rowconfigure(1, weight=1)
        logs.columnconfigure(0, weight=1)
        head = tk.Frame(logs, bg=WHITE)
        head.grid(row=0, column=0, sticky="ew", padx=13, pady=6)
        label(head, "运行日志", size=16, bold=True).pack(side="left")
        self.log_file = button(head, "打开日志文件", self.open_log, compact=True)
        self.log_file.pack(side="right")
        self.log_file.configure(state="disabled")
        tk.Checkbutton(
            head,
            text="跟随最新",
            variable=self.follow,
            bg=WHITE,
            fg=SECONDARY,
            activebackground=WHITE,
            selectcolor=WHITE,
            font=font(12),
            bd=0,
            highlightthickness=0,
            command=self.follow_latest,
        ).pack(side="right", padx=(0, 12))
        terminal = tk.Frame(logs, bg="#1C2C26")
        terminal.grid(row=1, column=0, sticky="nsew")
        self.log = tk.Text(
            terminal,
            height=4,
            wrap="word",
            bg="#1C2C26",
            fg="#E0E9DE",
            bd=0,
            font=font(13),
            spacing1=1,
            spacing3=2,
            padx=13,
            pady=8,
            highlightthickness=0,
            selectbackground="#486953",
            state="disabled",
        )
        scroll = ttk.Scrollbar(terminal, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        for tag, color in {
            "time": "#A8B7AC",
            "info": "#E0E9DE",
            "progress": "#ADD9C0",
            "success": "#C4E6A9",
            "warning": "#F3D193",
            "error": "#FFABA0",
        }.items():
            self.log.tag_configure(tag, foreground=color)
        self.empty_log = label(
            terminal,
            "任务开始后，这里会显示运行记录。",
            bg="#1C2C26",
            color="#B6C4B9",
            size=13,
        )
        self.empty_log.place(x=14, y=10)

    def show_date(self):
        now = datetime.now()
        today = f"{now.year} 年 {now.month} 月 {now.day} 日   星期{'一二三四五六日'[now.weekday()]}"
        if self.date.get() != today:
            self.date.set(today)

    def changed(self, *_):
        self.status.set("设置待保存")
        self.update_options()

    def update_options(self):
        self.enabled.set(
            f"已启用 {sum(v.get() for v in self.switches.values())} / {len(self.switches)}"
        )

    def follow_latest(self):
        if self.follow.get():
            self.log.see("end")

    def set_busy(self, busy):
        self.busy = busy
        for btn in self.actions:
            bg = "#E8ECE7" if busy else btn.normal_bg
            btn.configure(
                state="disabled" if busy else "normal", bg=bg, highlightbackground=bg
            )
        if busy:
            self.watch.grid_remove()
            self.once.grid_remove()
            self.stop.grid()
            self.stop.configure(state="normal")
        else:
            self.stop.grid_remove()
            self.watch.grid()
            self.once.grid()

    def select_page(self, key):
        if key == self.page:
            return
        self.page = key
        self.page_name.set(PAGES[key])
        for name, btn in self.nav_buttons.items():
            selected = name == key
            bg = RAIL_ACTIVE if selected else RAIL
            btn.configure(
                bg=bg, fg=WHITE if selected else "#C6D9CA", highlightbackground=bg
            )
        for child in self.body.winfo_children():
            child.destroy()
        self.actions = []
        form = tk.Frame(self.body, bg=WHITE)
        form.pack(fill="x", padx=14, pady=10)
        top = tk.Frame(form, bg=WHITE)
        top.pack(fill="x", pady=(0, 6))
        titles = {
            "overview": "日常功能",
            "orders": "订单设置",
            "field": "采集设置",
            "market": "出售条件",
            "home": "后勤设置",
        }
        label(top, titles[key], size=16, bold=True).pack(side="left")
        if key == "overview":
            label(top, textvariable=self.enabled, color=MUTED, size=12).pack(
                side="right"
            )
            grid = tk.Frame(form, bg=WHITE)
            grid.pack(fill="x")
            switches = [
                Switch(grid, title, self.switches[name])
                for name, title in OPTIONS.items()
            ]
            columns = 0

            def arrange(width):
                nonlocal columns
                count = 5 if width >= 850 else 4 if width >= 715 else 3
                if count == columns:
                    return
                for col in range(max(count, columns)):
                    grid.columnconfigure(
                        col,
                        weight=int(col < count),
                        uniform="options" if col < count else "",
                    )
                columns = count
                for i, control in enumerate(switches):
                    control.grid(
                        row=i // count,
                        column=i % count,
                        sticky="ew",
                        padx=(4 if i % count else 0, 0),
                        pady=2,
                    )

            arrange(self.body.winfo_width() - 30)
            grid.bind("<Configure>", lambda event: arrange(event.width))
            foot = tk.Frame(form, bg=WHITE)
            foot.pack(fill="x", pady=(6, 0))
            self.add_action(foot, "pending", "查看待核对流水", compact=True)
            tk.Checkbutton(
                foot,
                text="启动任务时最小化",
                variable=self.minimize,
                font=font(12),
                bg=WHITE,
                activebackground=WHITE,
                fg=SECONDARY,
                highlightthickness=0,
            ).pack(side="right")
        else:
            fields = {
                "orders": [
                    (FIELDS[k], self.vars[k])
                    for k in ("high_order_reward", "daily_refresh_limit")
                ]
                + [
                    ("订单卡位（1–16）", self.slot),
                    ("卡内材料序号（1–2）", self.need),
                    ("制作目标数量", self.batch),
                ],
                "field": [
                    ("目标材料（多项以逗号分隔）", self.targets),
                    ("每种材料采集点数", self.count),
                ],
                "market": [
                    (FIELDS[k], self.vars[k])
                    for k in (
                        "minimum_rise_percent",
                        "minimum_stack_income",
                        "history_days",
                    )
                ]
                + [("仅售商品（留空按行情）", self.only)],
                "home": [
                    ("烹饪食谱", self.food),
                    (FIELDS["food_batch"], self.vars["food_batch"]),
                    (
                        FIELDS["food_target_satiety"] + "（饱腹值）",
                        self.vars["food_target_satiety"],
                    ),
                ],
            }[key]
            grid = tk.Frame(form, bg=WHITE)
            grid.pack(fill="x")
            columns = 2 if key == "field" else 3
            for i, (title, var) in enumerate(fields):
                col = i % columns
                grid.columnconfigure(col, weight=1, uniform="fields")
                cell = tk.Frame(grid, bg=WHITE)
                cell.grid(
                    row=i // columns,
                    column=col,
                    sticky="ew",
                    padx=(0 if col == 0 else 12, 0),
                    pady=(1, 4),
                )
                label(cell, title, size=12, color=SECONDARY).pack(anchor="w")
                entry = tk.Entry(
                    cell,
                    textvariable=var,
                    bg="#F8FAF6",
                    fg=INK,
                    insertbackground=GREEN,
                    relief="flat",
                    highlightthickness=1,
                    highlightbackground=LINE,
                    highlightcolor=GREEN,
                    font=font(14),
                    width=4,
                )
                entry.pack(fill="x", ipady=3, pady=(3, 0))
            if key == "field":
                Switch(form, "骑乘飞行奇波", self.flight).pack(anchor="w", pady=(3, 2))
            groups = {
                "orders": [("orders", "refresh", "produce")],
                "field": [("gather", "approach")],
                "market": [("scan", "sell")],
                "home": [
                    ("cook", "feed", "kitchen-day"),
                    ("collect-buildings", "collect-ranch", "dispatch"),
                ],
            }
            for commands in groups[key]:
                row = tk.Frame(form, bg=WHITE)
                row.pack(fill="x", pady=(5, 0))
                for i, what in enumerate(commands):
                    self.add_action(
                        row, what, kind="primary" if i == 0 else "plain", compact=True
                    )

    def add_action(self, parent, command, title=None, *, kind="plain", compact=False):
        btn = button(
            parent,
            title or ("开始采集" if command == "gather" else COMMANDS[command]),
            lambda: self.start(command),
            kind=kind,
            compact=compact,
        )
        btn.pack(side="left", padx=(0, 7))
        btn.normal_bg = btn.cget("bg")
        if self.busy:
            btn.configure(state="disabled", bg="#E8ECE7", highlightbackground="#E8ECE7")
        self.actions.append(btn)
