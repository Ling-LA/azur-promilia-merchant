from datetime import datetime
import tkinter as tk
from tkinter import ttk

from .features import BACKGROUND_AVAILABLE, BACKGROUND_DISABLED
from .food_recipes import KNOWN_FOOD_RECIPES, SHOP_ONLY_FOOD_RECIPES
from .sale_categories import SALE_CATALOGUE, SALE_CATEGORIES
from .ui_materials import ChoiceField, material_choices, sale_choices
from .ui_widgets import (
    BANNER,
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
    TaskBanner,
    button,
    card,
    font,
    icon,
    label,
)


PAGES = {
    "overview": "值守总览",
    "background": "后台运行",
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
    "daily_seeds": "耕作小屋自动补种",
}
PAGE_OPTIONS = {
    "orders": (
        ("daily_orders", "处理订单"),
        ("auto_refresh", "自动刷新"),
        ("auto_craft", "自动制作"),
        ("auto_field_supply", "采集补料"),
    ),
    "field": (("auto_field_supply", "订单缺料时采集"),),
    "market": (("daily_sell", "按行情出售"),),
    "home": (
        ("daily_building", "建筑收产"),
        ("daily_ranch", "牧场收产"),
        ("daily_labor_dispatch", "劳作派遣"),
        ("daily_ranch_dispatch", "牧场派遣"),
        ("daily_food", "餐桌补餐"),
        ("daily_seeds", "小屋补种"),
    ),
}
COMMANDS = {
    "minimized-soak": "最小化后台驻留验证",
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
    "fill-seeds": "立即补种",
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
        width, height = min(1170, sw - 44), min(780, sh - 88)
        root.geometry(f"{width}x{height}+{(sw - width) // 2}+{(sh - height) // 2}")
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
        self.avoid_obstacles = tk.BooleanVar(root, cfg.get("gather_avoid_obstacles", True))
        self.auto_battle = tk.BooleanVar(root, cfg.get("gather_auto_battle", True))
        self.minimize = tk.BooleanVar(root, cfg.get("ui_minimize_on_start", True))
        self.background_run = tk.BooleanVar(root, BACKGROUND_AVAILABLE and cfg.get("background_run", False))
        self.background_switch = tk.BooleanVar(root, False)
        self.background_action = string("开启后台")
        self.background_note = string("开启后立即收起游戏并静音。任务之间保持收起，关闭后台即可恢复。")
        self.only = string(cfg.get("sale_only", ""))
        self.sale_categories = {
            key: tk.BooleanVar(root, cfg[key]) for key in SALE_CATEGORIES
        }
        self.auto_food = tk.BooleanVar(
            root, cfg.get("food_auto_select", "food_recipe" not in cfg)
        )
        self.food = string(
            cfg.get("food_recipe", "" if self.auto_food.get() else "惊奇爆谷")
        )
        self.slot, self.need, self.batch = (
            string(cfg.get(key, 1))
            for key in ("ui_produce_slot", "ui_produce_need", "ui_produce_count")
        )
        self.task_name, self.stage = string("等待启动任务"), string("待命")
        self.elapsed, self.next_check = string("—"), string("—")
        self.elapsed_title, self.check_title = string("运行时长"), string("下次检查")
        self.task_detail = string("")
        self.badge, self.status = string("空闲"), string("设置会自动保存")
        self.release_status = string("")
        self.page_name, self.date, self.enabled = string(""), string(""), string("")
        self.follow = tk.BooleanVar(root, True)
        self.alerts_only = tk.BooleanVar(root, False)
        self.logs_expanded = False
        self.page = ""
        self.busy = False
        self.actions = []
        self.icons = {k: icon(root, k, 19, MINT) for k in PAGES}
        self.app_icon = icon(root, "brand", 36, GOLD)
        root.iconphoto(True, self.app_icon)
        self.build_sidebar()
        self.build_main()
        self.badge.trace_add("write", self.paint_state)
        self.paint_state()
        self.select_page("background" if self.background_run.get() else "overview")
        self.set_busy(False)
        self.show_date()
        self.update_options()
        self.settings_vars = dict(
            **self.vars,
            **self.switches,
            **self.sale_categories,
            gather_targets=self.targets,
            gather_nodes=self.count,
            gather_flight=self.flight,
            gather_avoid_obstacles=self.avoid_obstacles,
            gather_auto_battle=self.auto_battle,
            ui_minimize_on_start=self.minimize,
            background_run=self.background_run,
            sale_only=self.only,
            food_recipe=self.food,
            food_auto_select=self.auto_food,
            ui_produce_slot=self.slot,
            ui_produce_need=self.need,
            ui_produce_count=self.batch,
        )
        for key, value in self.settings_vars.items():
            value.trace_add("write", lambda *_, key=key: self.changed(key))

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
        tk.Frame(rail, bg=RAIL_ACTIVE, height=1).grid(row=1, sticky="ew", padx=16)
        nav = tk.Frame(rail, bg=RAIL)
        nav.grid(row=2, sticky="ew", padx=9, pady=(17, 0))
        self.nav_buttons = {}
        self.nav_marks = {}
        for key, name in PAGES.items():
            row = tk.Frame(nav, bg=RAIL)
            row.pack(fill="x", pady=2)
            mark = tk.Frame(row, width=3, bg=RAIL)
            mark.pack(side="left", fill="y")
            self.nav_marks[key] = mark
            btn = tk.Button(
                row,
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
                fg=MINT,
                activebackground=RAIL_ACTIVE,
                activeforeground=WHITE,
                command=lambda key=key: self.select_page(key),
            )
            btn.configure(text="  " + name)
            btn.pack(side="left", fill="x", expand=True)
            self.nav_buttons[key] = btn
        footer = tk.Frame(rail, bg=RAIL)
        footer.grid(row=4, sticky="ew", padx=15, pady=(12, 18))
        self.launch_button = button(footer, "启动游戏", self.launch_game, kind="rail")
        self.launch_button.pack(fill="x", pady=(0, 3))
        button(footer, "选择启动入口…", self.choose_game_entry, kind="rail", compact=True).pack(fill="x", pady=(0, 8))
        tk.Frame(footer, bg=RAIL_ACTIVE, height=1).pack(fill="x", pady=(0, 10))
        label(
            footer,
            textvariable=self.status,
            bg=RAIL,
            color=MINT,
            size=12,
            wraplength=146,
            justify="left",
        ).pack(anchor="w")
        self.release_label = label(
            footer, textvariable=self.release_status, bg=RAIL, color=MINT, size=11
        )
        self.release_label.pack(anchor="w", pady=(4, 0))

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

        hero = TaskBanner(main, padx=18, pady=13)
        hero.grid(row=1, sticky="ew")
        hero.columnconfigure(0, weight=1)
        title = tk.Frame(hero, bg=BANNER)
        title.grid(row=0, column=0, sticky="w")
        label(title, "当前任务", size=13, color=MINT, bg=BANNER, bold=True).pack(
            side="left"
        )
        self.state_label = label(
            title,
            textvariable=self.badge,
            size=11,
            bg=RAIL_ACTIVE,
            color=WHITE,
            padx=7,
            pady=1,
        )
        self.state_label.pack(side="left", padx=(9, 0))
        label(
            hero,
            textvariable=self.task_name,
            size=25,
            color=WHITE,
            bg=BANNER,
            bold=True,
        ).grid(row=1, column=0, sticky="w", pady=(3, 1))
        controls = tk.Frame(hero, bg=BANNER)
        controls.grid(row=2, column=1, sticky="es", padx=(10, 0))
        self.watch = button(
            controls, "启动每日驻留", lambda: self.start("watch"), kind="cream"
        )
        self.watch.grid(row=0, column=1, padx=(6, 0))
        self.once = button(controls, "执行一次", lambda: self.start("run"), kind="rail")
        self.once.grid(row=0, column=0)
        self.stop = button(controls, "停止任务  F8", self.cancel, kind="stop")
        self.stop.grid(row=0, column=1)
        metrics = tk.Frame(hero, bg=BANNER)
        metrics.grid(row=2, column=0, sticky="w", pady=(8, 0))
        for col, (title, caption, var) in enumerate(
            (
                ("当前阶段", "", self.stage),
                ("", self.elapsed_title, self.elapsed),
                ("", self.check_title, self.next_check),
            )
        ):
            if col:
                tk.Frame(metrics, width=1, height=26, bg="#526C83").pack(
                    side="left", padx=13
                )
            cell = tk.Frame(metrics, bg=BANNER)
            cell.pack(side="left")
            label(cell, title, textvariable=caption, size=11, color=MINT, bg=BANNER).pack(anchor="w")
            label(
                cell, textvariable=var, size=14, color=WHITE, bg=BANNER, bold=True
            ).pack(anchor="w")
        self.progress_line = label(
            hero,
            textvariable=self.task_detail,
            size=12,
            color="#E0EFF7",
            bg=BANNER,
            justify="left",
        )
        self.progress_line.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.progress_line.grid_remove()
        hero.bind("<Configure>", self.fit_task_detail, add="+")

        self.body = card(main)
        self.body.grid(row=2, sticky="ew", pady=(12, 12))
        logs = card(main)
        logs.grid(row=3, sticky="nsew")
        logs.rowconfigure(1, weight=1)
        logs.columnconfigure(0, weight=1)
        head = tk.Frame(logs, bg=WHITE)
        head.grid(row=0, column=0, sticky="ew", padx=13, pady=6)
        label(head, "实时日志", size=16, bold=True).pack(side="left")
        self.expand_log = button(head, "展开日志", self.toggle_log_area, compact=True)
        self.expand_log.pack(side="right", padx=(5, 0))
        self.log_file = button(head, "打开文件", self.open_log, compact=True)
        self.log_file.pack(side="right")
        self.log_file.configure(state="disabled")
        self.follow_button = tk.Checkbutton(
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
        )
        self.follow_button.pack(side="right", padx=(0, 12))
        tk.Checkbutton(
            head,
            text="仅看提醒",
            variable=self.alerts_only,
            bg=WHITE,
            fg=SECONDARY,
            activebackground=WHITE,
            selectcolor=WHITE,
            font=font(12),
            bd=0,
            highlightthickness=0,
            command=self.apply_log_filter,
        ).pack(side="right", padx=(0, 6))
        terminal_bg = "#182A3C"
        terminal = tk.Frame(logs, bg=terminal_bg)
        terminal.grid(row=1, column=0, sticky="nsew")
        self.log = tk.Text(
            terminal,
            height=4,
            wrap="word",
            bg=terminal_bg,
            fg="#E1EAF2",
            bd=0,
            font=font(13),
            spacing1=1,
            spacing3=2,
            padx=13,
            pady=8,
            highlightthickness=0,
            selectbackground="#3D5C7B",
            state="disabled",
        )
        scroll = ttk.Scrollbar(terminal, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.log.bind("<Configure>", lambda _event: self.follow_latest())
        for tag, color in {
            "time": "#A2B5C8",
            "info": "#E1EAF2",
            "progress": "#A5D6EE",
            "success": "#A3E4C7",
            "warning": "#F3D193",
            "error": "#FFABA0",
        }.items():
            self.log.tag_configure(tag, foreground=color)
        self.log.tag_configure("time", font=("Consolas", -13))
        self.empty_log = label(
            terminal,
            "任务开始后，这里会显示运行记录。",
            bg=terminal_bg,
            color="#B4C7D8",
            size=13,
        )
        self.empty_log.place(x=14, y=10)

    def paint_state(self, *_):
        colors = {
            "运行中": ("#276457", "#D6FFEA"),
            "等待中": ("#685430", "#FFE5A8"),
            "正在停止": ("#784535", "#FFE3CE"),
            "已停止": ("#73414E", "#FFE1E8"),
            "已失败": ("#812F40", "#FFE1E8"),
            "已完成": ("#285E52", "#D7FFEB"),
        }
        bg, fg = colors.get(self.badge.get(), (RAIL_ACTIVE, "#E1EEF8"))
        self.state_label.configure(bg=bg, fg=fg)

    def fit_task_detail(self, event):
        width = max(200, event.width - 40)
        if (
            self.progress_line.winfo_pixels(self.progress_line.cget("wraplength"))
            != width
        ):
            self.progress_line.configure(wraplength=width)

    def toggle_log_area(self):
        self.logs_expanded = not self.logs_expanded
        if self.logs_expanded:
            self.body.grid_remove()
        else:
            self.body.grid()
        self.body.master.rowconfigure(2, weight=2 if self.page == "background" and not self.logs_expanded else 0)
        self.expand_log.configure(text="收起日志" if self.logs_expanded else "展开日志")

    def apply_log_filter(self):
        alerts = self.alerts_only.get()
        self.log.tag_configure("routine", elide=alerts)
        self.refresh_log_placeholder()
        self.follow_latest()

    def refresh_log_placeholder(self):
        if self.log.compare("end-1c", "==", "1.0"):
            self.empty_log.configure(text="任务开始后，这里会显示运行记录。")
        elif self.alerts_only.get() and not self.log.tag_nextrange(
            "attention", "1.0", "end"
        ):
            self.empty_log.configure(text="当前任务暂无提醒或错误。")
        else:
            self.empty_log.place_forget()
            return
        self.empty_log.place(x=14, y=10)

    def show_date(self):
        now = datetime.now()
        today = f"{now.year} 年 {now.month} 月 {now.day} 日   星期{'一二三四五六日'[now.weekday()]}"
        if self.date.get() != today:
            self.date.set(today)

    def update_options(self):
        self.enabled.set(
            f"已启用 {sum(v.get() for v in self.switches.values())} / {len(self.switches)}"
        )

    def follow_latest(self):
        if self.follow.get():
            self.log.yview_moveto(1.0)

    def set_busy(self, busy):
        self.busy = busy
        for btn in self.actions:
            bg = "#E6ECF1" if busy else btn.normal_bg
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
        if self.logs_expanded:
            self.toggle_log_area()
        self.page = key
        self.page_name.set(PAGES[key])
        for name, btn in self.nav_buttons.items():
            selected = name == key
            bg = RAIL_ACTIVE if selected else RAIL
            self.nav_marks[name].configure(bg=GOLD if selected else RAIL)
            btn.configure(bg=bg, fg=WHITE if selected else MINT, highlightbackground=bg)
        for child in self.body.winfo_children():
            child.destroy()
        self.actions = []
        self.body.master.rowconfigure(2, weight=2 if key == "background" else 0)
        self.body.grid_configure(sticky="nsew" if key == "background" else "ew")
        if key == "background":
            if not BACKGROUND_AVAILABLE:
                label(self.body, BACKGROUND_DISABLED, color=MUTED).pack(anchor="nw", padx=16, pady=14)
                return
            from .ui_preview import GamePreviewPage

            GamePreviewPage(self.body, self.background_switch, self.background_action,
                            self.background_note).pack(fill="both", expand=True)
            return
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
            if BACKGROUND_AVAILABLE:
                button(foot, "打开后台运行", lambda: self.select_page("background"), compact=True).pack(side="left", padx=5)
            tk.Checkbutton(
                foot,
                text="前台任务启动时最小化面板",
                variable=self.minimize,
                font=font(12),
                bg=WHITE,
                activebackground=WHITE,
                fg=SECONDARY,
                highlightthickness=0,
            ).pack(side="right")
        else:
            daily = tk.Frame(form, bg=WHITE)
            daily.pack(fill="x", pady=(0, 4))
            label(daily, "日常", size=12, color=SECONDARY).grid(
                row=0, column=0, padx=(0, 5)
            )
            columns = 3 if key == "home" else len(PAGE_OPTIONS[key])
            for i, (option, title) in enumerate(PAGE_OPTIONS[key]):
                Switch(daily, title, self.switches[option]).grid(
                    row=i // columns, column=1 + i % columns,
                    sticky="ew", padx=(0, 4), pady=1,
                )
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
                    ("目标材料", self.targets),
                    ("手动采集点数（每种材料）", self.count),
                ],
                "market": [
                    (FIELDS[k], self.vars[k])
                    for k in (
                        "minimum_rise_percent",
                        "minimum_stack_income",
                        "history_days",
                    )
                ]
                + [("仅售商品（所选分类内，可留空）", self.only)],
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
                caption = label(cell, title, size=12, color=SECONDARY)
                caption.pack(anchor="w")
                if var is self.targets or var is self.food or var is self.only:
                    if var is self.targets:
                        picker = ChoiceField(
                            cell, var, "选择目标材料", material_choices
                        )
                    elif var is self.only:
                        picker = ChoiceField(
                            cell, var, "选择仅售商品", sale_choices,
                            editable=True,
                            annotations={name: SALE_CATEGORIES[group] for name, group in SALE_CATALOGUE.items()},
                            hint="留空时可出售已开启分类中的商品。不同品质分别勾选。",
                        )
                    else:
                        picker = ChoiceField(
                            cell,
                            var,
                            "选择烹饪食谱",
                            lambda: KNOWN_FOOD_RECIPES,
                            require_selection=lambda: not self.auto_food.get(),
                            annotations={
                                name: "料理铺" for name in SHOP_ONLY_FOOD_RECIPES
                            },
                            hint="自动制作以当前烹饪锅可用食谱为准。",
                        )
                    picker.pack(fill="x", pady=(3, 0))
                    caption.configure(cursor="hand2")
                    caption.bind("<Button-1>", picker.open)
                    continue
                entry = tk.Entry(
                    cell,
                    textvariable=var,
                    bg="#F6F8FB",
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
                movement = tk.Frame(form, bg=WHITE)
                movement.pack(anchor="w", pady=(3, 2))
                Switch(movement, "骑乘飞行奇波", self.flight).pack(side="left")
                Switch(movement, "识别前方障碍", self.avoid_obstacles).pack(side="left", padx=5)
                Switch(form, "普通遇敌自动战斗", self.auto_battle).pack(anchor="w", pady=(2, 0))
            elif key == "market":
                categories = tk.Frame(form, bg=WHITE)
                categories.pack(anchor="w", pady=(3, 2))
                label(categories, "允许出售", size=12, color=SECONDARY).pack(side="left")
                for setting, title in SALE_CATEGORIES.items():
                    Switch(categories, title, self.sale_categories[setting]).pack(side="left", padx=4)
            elif key == "home":
                Switch(top, "自动选择合适食谱", self.auto_food).pack(side="right")
            groups = {
                "orders": [("orders", "refresh", "produce")],
                "field": [("gather", "approach")],
                "market": [("scan", "sell")],
                "home": [
                    ("cook", "feed", "kitchen-day"),
                    ("collect-buildings", "collect-ranch", "dispatch", "fill-seeds"),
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
            btn.configure(state="disabled", bg="#E6ECF1", highlightbackground="#E6ECF1")
        self.actions.append(btn)
