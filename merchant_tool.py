import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image

from merchant.engine import GameDayChanged, ReceiptPending, Runner, identity
from merchant.facility import NoUsableSource
from merchant.field import Field, FieldTargetUnavailable, NodeReadTimeout
from merchant.home import Home
from merchant.game_login import LauncherRequired, attach_game, recover_with_launcher
from merchant.navigation import Navigation, OrderEntryUnavailable, SceneUnavailable
from merchant.ocr import OCR, OCRUnavailable
from merchant.routes import teach
from merchant.store import GAME_ZONE, HOME_RETRY, Ledger, next_game_reset
from merchant.features import BACKGROUND_AVAILABLE, BACKGROUND_DISABLED
from merchant.strategy import dispatch_sites, food_target, policy
from merchant.task_events import step
from merchant.vision import ROOT, Reader
from merchant.window import (
    FocusLost,
    Game,
    GameNotRunning,
    StopRequested,
    Stopped,
    keep_system_awake,
    normalize_frame,
)


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str), flush=True)


def report_orders(state, cfg):
    remaining = state["refresh"] if state["refresh"] is not None else "未识别"
    print(
        f"看板剩余 {len(state['orders'])} 张订单。游戏刷新余量 {remaining}，"
        f"今日工具已刷新 {state['refresh_used']}/{cfg['daily_refresh_limit']} 次，"
        f"当前可用 {state['refresh_available']} 次。",
        flush=True,
    )


def wait_for_daily_check(game, when):
    # Waiting never takes focus from another application. F8 and the manager's
    # stop flag remain effective even while the game is in the background.
    while datetime.now(GAME_ZONE) < when:
        game.check_stop()
        time.sleep(0.2)
    announced = False
    while True:
        game.check_stop()
        if game.foreground(reconnect=True):
            try:
                game.check()
                return
            except FocusLost:
                pass
        if not announced:
            print("正在等待游戏回到前台，F8 可停止。", flush=True)
            announced = True
        time.sleep(0.2)


def wait_after_focus_loss(game):
    step("等待游戏回到前台", "操作已暂停，切回游戏会核对流水并继续，F8 可停止", state="等待中")
    wait_for_daily_check(game, datetime.now(GAME_ZONE))
    step("恢复前台任务", "游戏已回到前台，重新核对当前画面和已有流水")


def gather_with_focus_recovery(runner, field, item, count, stop_at, flight):
    first_receipt = runner.db.last_action_id()
    resumed = False
    last_retry_count = -1
    last_distance_retry = -1
    route_retries = 0
    while True:
        try:
            runner.reconcile()
            done = (
                runner.db.verified_gather_points_since(item, first_receipt)
                if resumed else 0
            )
            if resumed:
                step("恢复采集", f"{item} 已核实 {done}/{count} 点")
            if done >= count:
                field.gathering_routes.pop(item, None)
                return {"item": item, "points": done}
            result = field.gather_points(item, count - done, stop_at, flight)
            if resumed:
                return {
                    "item": item, "points": done + result["points"],
                    "points_before_resume": done, "resumed_batch": result,
                }
            return result
        except FocusLost:
            step("等待游戏窗口", f"{item} 采集已暂停，切回游戏后核对进度", state="等待中")
            wait_for_daily_check(runner.g, datetime.now(GAME_ZONE))
            resumed = True
        except FieldTargetUnavailable as error:
            distance_timeout = isinstance(error, NodeReadTimeout)
            if (not distance_timeout and error.retry_at is None) or runner.db.pending():
                raise
            done = runner.db.verified_gather_points_since(item, first_receipt)
            if done >= count:
                field.gathering_routes.pop(item, None)
                return {"item": item, "points": done}
            if distance_timeout:
                if done == last_distance_retry:
                    raise NodeReadTimeout(
                        f"{item} 重新核对图鉴后仍未读清目标距离，已核实 {done}/{count} 点"
                    ) from error
                last_distance_retry = done
                step("核对图鉴追踪", f"{item} 距离读数超时，重新核对当前追踪和库存")
                resumed = True
                continue
            now = time.monotonic()
            if last_retry_count != done:
                last_retry_count, route_retries = done, 0
            # Six two-minute route cooldowns include the ten-minute enemy cooldown.
            # Time spent waiting for focus must not consume a search attempt.
            if route_retries >= 6 or error.retry_at <= now:
                raise FieldTargetUnavailable(
                    f"{item} 路线复查后仍未能继续，已核实 {done}/{count} 点。{error}"
                ) from error
            route_retries += 1
            delay = error.retry_at - now
            step("等待采集路线", f"{item} 已核实 {done}/{count} 点，{delay:.0f} 秒后继续换点", state="等待中")
            wait_for_daily_check(runner.g, datetime.now(GAME_ZONE) + timedelta(seconds=delay))
            resumed = True


def run_daily(game, reader, db, cfg, watch, *, read_food_target=None):
    orders_enabled = cfg.get("daily_orders", True)
    check_background_input = cfg.get("background_run", False)
    scanned_days = set()
    last_board_day = None
    previous_day = None
    known_orders = []
    home_due = {}
    scene_retries = {"orders": 0, "market": 0}
    order_due = None
    market_due = None
    resume_orders = False
    interrupted_budget = None
    food_cfg = cfg
    enabled = []
    if (
        cfg.get("daily_building", True) or cfg.get("daily_ranch", True)
        or any(dispatch_sites(cfg)) or cfg.get("daily_seeds", False)
    ):
        enabled.append("collect")
    if cfg.get("daily_food", True):
        enabled.append("food")

    def maintenance_due():
        return any(due <= datetime.now(GAME_ZONE) for due in home_due.values())

    def maintain_home(runner):
        nonlocal food_cfg
        home = Home(runner)
        for stage, due in list(home_due.items()):
            now = datetime.now(GAME_ZONE)
            if due > now:
                continue
            runner.check_day()
            # A focus loss, F8 or unresolved receipt inside this stage must not
            # send us straight back to its first collection/feeding action.
            home_due[stage] = db.record_home_check(
                runner.run_day, stage, now, complete=False
            )
            try:
                if stage == "collect":
                    show(home.collect_daily(cfg))
                    complete = True
                else:
                    if watch and read_food_target is not None:
                        try:
                            target = read_food_target()
                        except (OSError, ValueError) as error:
                            print(
                                f"未读到已保存的补餐目标，沿用上次设置。{error}",
                                flush=True,
                            )
                        else:
                            food_cfg = {**cfg, "food_target_satiety": target}
                    report = home.maintain(food_cfg)
                    show(report)
                    complete = not report.get("retry")
            except FocusLost:
                if not watch:
                    home_due[stage] = datetime.now(GAME_ZONE)
                raise
            except (SceneUnavailable, OCRUnavailable) as error:
                if db.pending():
                    raise
                print(f"本轮家园暂缓，继续处理订单。{error}", flush=True)
                complete = False
            runner.check_day()
            home_due[stage] = db.record_home_check(
                runner.run_day, stage, datetime.now(GAME_ZONE), complete=complete
            )

    def report_first_board(day, board):
        nonlocal last_board_day
        if last_board_day == day:
            return
        last_board_day = day
        cards = (
            "、".join(f"{c['slot'] + 1}. {c['name']}" for c in board["orders"]) or "无"
        )
        print(
            f"游戏日 {day} · 首个完整看板 {board['quota'][0]}/{board['quota'][1]} · 免费刷新 {board.get('refresh')} · 订单 {cards}",
            flush=True,
        )

    while True:
        runner = Runner(game, reader, db, cfg)
        run_day = runner.run_day
        if interrupted_budget is not None and interrupted_budget[0] == run_day:
            runner.steps = interrupted_budget[1]
        interrupted_budget = None
        phase = "reconcile"
        try:
            pending = db.pending()
            runner.reconcile()
            if check_background_input:
                phase = "background_input"
                game.verify_world_controls(runner.nav)
                check_background_input = False
                phase = "reconcile"
            now = datetime.now(GAME_ZONE)
            if previous_day != run_day:
                known_orders = [] if orders_enabled else None
                scene_retries = {"orders": 0, "market": 0}
                if previous_day is not None and (orders_enabled or cfg.get("daily_sell", True)):
                    # Reopen at reset even when yesterday's board remains visible.
                    runner.nav.go("hub")
                stored = db.home_checks(run_day) if watch and enabled else {}
                home_due = {stage: stored.get(stage, now) for stage in enabled}
                resume_orders = (
                    orders_enabled and watch
                    and previous_day is None
                    and any(stage in stored for stage in enabled)
                )
                if resume_orders:
                    labels = {"collect": "收产、补种与派遣", "food": "补餐"}
                    schedule = "、".join(
                        f"{labels[stage]} {due:%H:%M}"
                        for stage, due in home_due.items()
                    )
                    print(
                        f"已恢复本游戏日的家园计划（{schedule}），先继续订单。",
                        flush=True,
                    )
                previous_day = run_day
                order_due = now if orders_enabled else None
                market_due = now if not orders_enabled and cfg.get("daily_sell", True) else None
            if (
                orders_enabled and watch
                and pending
                and pending["kind"]
                in {
                    "field_gather",
                    "craft",
                    "claim",
                    "gather",
                    "route",
                    "submit",
                    "refresh",
                }
            ):
                resume_orders = True
                order_due = now
            if not resume_orders and maintenance_due():
                phase = "home"
                runner.unsolved = known_orders or []
                maintain_home(runner)
            runner.check_day()
            if orders_enabled and order_due <= datetime.now(GAME_ZONE):
                phase = "orders"
                state = runner.orders(
                    quote_scan_days=scanned_days,
                    on_first_board=report_first_board if watch else None,
                    maintenance_due=maintenance_due if watch and enabled else None,
                )
                scene_retries["orders"] = 0
                resume_orders = False
                runner.check_day()
                if state is None:
                    known_orders = runner.unsolved
                    print("暂存当前订单进度，开始到期的家园维护。", flush=True)
                    continue
                known_orders = state["orders"]
                report_orders(state, cfg)
                runner.check_day()
                now = datetime.now(GAME_ZONE)
                order_due = (
                    now + HOME_RETRY
                    if runner.unsolved
                    else next_game_reset(now, db.reset_hour) + timedelta(minutes=1)
                )
                if runner.unsolved and isinstance(runner.field_retry_at, (float, int)):
                    seconds = max(0, runner.field_retry_at - time.monotonic())
                    order_due = min(order_due, now + timedelta(seconds=seconds))
                if cfg.get("daily_sell", True):
                    market_due = now
            if market_due is not None and market_due <= datetime.now(GAME_ZONE):
                phase = "market"
                if known_orders is None:
                    known_orders = runner.sale_reservations()
                    runner.check_day()
                runner.unsolved = known_orders
                report = runner.market(bool(known_orders), execute=True)
                scene_retries["market"] = 0
                show(report)
                runner.check_day()
                market_due = (
                    datetime.now(GAME_ZONE) + HOME_RETRY
                    if report.get("retry")
                    else None
                )
            if not watch:
                return
        except (StopRequested, ReceiptPending):
            raise
        except FocusLost:
            interrupted_budget = (run_day, runner.steps)
            resume_orders = resume_orders or phase == "orders"
            wait_after_focus_loss(game)
            continue
        except OCRUnavailable as err:
            if not watch:
                raise
            pending = db.pending()
            if pending:
                print(
                    f"OCR 暂不可用，保留流水 {pending['id']}，下轮先复核。{err}",
                    flush=True,
                )
            else:
                print(f"OCR 暂不可用，稍后重新读取画面。{err}", flush=True)
            if phase == "market":
                market_due = datetime.now(GAME_ZONE) + HOME_RETRY
            elif orders_enabled:
                resume_orders = True
                order_due = datetime.now(GAME_ZONE) + HOME_RETRY
        except Stopped as err:
            if phase == "background_input":
                raise
            if phase != "reconcile" and db.pending():
                # A fresh cycle starts with reconciliation. An ambiguous receipt
                # raises ReceiptPending before any further normal actions.
                resume_orders = resume_orders or phase == "orders"
                print(f"上一笔操作尚未核实，重新读取回执。{err}", flush=True)
                continue
            if db.day != run_day or isinstance(err, GameDayChanged):
                print(
                    f"游戏日 {run_day} 已结束，重新读取家园、看板和行情。", flush=True
                )
                continue
            if not watch:
                raise
            delay = HOME_RETRY
            if isinstance(err, OrderEntryUnavailable) and phase == "orders":
                if cfg.get("background_run"):
                    raise Stopped(
                        "后台点击看板入口两次后仍在家园中枢，当前客户端未响应后台输入，已停止。"
                        "可关闭后台运行后使用前台模式"
                    ) from err
                # No transaction was started. The same home shortcut was still
                # visible after both clicks, independent of prior map failures.
                delay = timedelta(seconds=10)
            elif isinstance(err, SceneUnavailable) and phase in scene_retries:
                # Receipt-free navigation can still be settling on the previous
                # workshop page. Re-observe promptly before the normal idle wait.
                retries = scene_retries[phase]
                if retries < 2:
                    delay = timedelta(seconds=(3, 10)[retries])
                    scene_retries[phase] += 1
            print(
                f"本轮暂停，{int(delay.total_seconds())} 秒后重新识别。{err}",
                flush=True,
            )
            if phase == "market":
                market_due = datetime.now(GAME_ZONE) + delay
            elif orders_enabled:
                resume_orders = True
                order_due = datetime.now(GAME_ZONE) + delay
        now = datetime.now(GAME_ZONE)
        if db.day != run_day:
            continue
        reset_check = next_game_reset(now, db.reset_hour) + timedelta(minutes=1)
        # Failed or interrupted field work gets the next opportunity. Otherwise
        # an idle worker can visit just the due home stage without rereading orders.
        next_time = min(
            reset_check, order_due or reset_check, market_due or reset_check
        )
        if home_due and not resume_orders:
            next_time = min(next_time, *home_due.values())
        if next_time > now:
            print(f"下次检查 {next_time:%m-%d %H:%M:%S}，F8 停止。", flush=True)
        else:
            print("已有检查到期，立即继续。", flush=True)
        wait_for_daily_check(game, next_time)


def parser():
    p = argparse.ArgumentParser(description="蓝色星原 · 家园行商")
    commands = p.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="识别当前游戏或指定截图")
    inspect.add_argument("image", nargs="?")
    for name, desc in [
        ("approach", "追踪指定采集物并走近"),
        ("gather", "追踪、接近并采集一处材料"),
    ]:
        field = commands.add_parser(name, help=desc)
        field.add_argument("item")
        field.add_argument("--walk", action="store_true", help="使用地面移动")
        if name == "approach":
            field.add_argument(
                "--stop-at", type=int, default=3, choices=range(1, 151), metavar="米"
            )
        else:
            field.add_argument("--count", type=int, default=1, help="各材料采集点数")
            field.add_argument(
                "--next", action="append", default=[], help="完成后切换的下一种采集物"
            )
    for name, desc in [
        ("scan", "遍历背包，记录当日行情"),
        ("run", "补料制作、交单、刷新、出售"),
        ("orders", "处理订单与缺料"),
        ("refresh", "仅按刷新预算替换低价值普通订单"),
        ("sell", "仅按策略出售，独立于订单任务"),
        ("watch", "驻留运行并在下一日继续"),
        ("history", "显示历史行情"),
        ("pending", "查看待核对操作"),
        ("collect-buildings", "点击家园中枢建筑篮子"),
        ("collect-ranch", "点击家园中枢牧场篮子"),
        ("fill-seeds", "按星级从高到低补满耕作小屋种子空位"),
        ("dispatch", "填补劳作管理和牧场管理的奇波空位"),
        ("cook", "按指定食谱制作并领取食物"),
        ("feed", "饱腹低于 1000 时用已有食物补至设定值"),
        ("kitchen-day", "按目标饱腹值制作并补充餐桌"),
    ]:
        cmd = commands.add_parser(name, help=desc)
        if name == "sell":
            cmd.add_argument("--only", help="仅出售指定商品，多个完整商品名用逗号分隔")
            cmd.add_argument("--limit", type=int, help="最多出售的组数")
        if name == "refresh":
            cmd.add_argument("--limit", type=int, help="本轮最多刷新的次数")
        if name == "cook":
            cmd.add_argument("--recipe")
            cmd.add_argument("--count", type=int, choices=range(1, 101))
    resolve = commands.add_parser("resolve", help="人工核对后标记一笔未决流水")
    resolve.add_argument("id", type=int)
    resolve.add_argument("outcome", choices=["verified", "cancelled"])
    record = commands.add_parser("teach", help="为其他材料录制一条可复用采集或制作路线")
    record.add_argument("item")
    record.add_argument("--kind", choices=["craft", "gather"], default="gather")
    record.add_argument("--yield", dest="amount", type=int, default=1)
    record.add_argument("--input", action="append", default=[], metavar="材料=数量")
    record.add_argument("--slot", type=int, choices=range(1, 5))
    record.add_argument("--need", type=int, choices=range(1, 3), default=1)
    prep = commands.add_parser("supply-step", help="只执行选中订单的一步补料或生产")
    prep.add_argument("--slot", type=int, choices=range(1, 17), required=True)
    prep.add_argument("--need", type=int, choices=range(1, 3), default=1)
    prep.add_argument("--count", type=int, default=1)
    produce = commands.add_parser("produce", help="按订单制作到目标数量，包括下级部件")
    produce.add_argument("--slot", type=int, choices=range(1, 17), default=1)
    produce.add_argument("--order", help="制作指定名称订单的材料")
    produce.add_argument("--need", type=int, choices=range(1, 3), default=1)
    produce.add_argument("--count", type=int, default=1)
    produce.add_argument(
        "--ingredient", type=int, choices=range(1, 5), help="制作指定的下级部件"
    )
    trace = commands.add_parser("trace", help="沿订单的一条原料来源链预览并返回看板")
    trace.add_argument("--slot", type=int, choices=range(1, 17), required=True)
    trace.add_argument("--need", type=int, choices=range(1, 3), default=1)
    return p


def menu():
    print("\n蓝色星原 · 家园行商\n")
    choices = {
        "1": "inspect",
        "2": "scan",
        "3": "run",
        "4": "orders",
        "5": "sell",
        "6": "watch",
        "7": "history",
        "8": "pending",
        "9": "refresh",
    }
    print(
        "1 识别当前画面     2 扫描当日行情\n3 执行完整日常     4 仅处理订单和制作\n"
        "5 独立出售高价货品 6 驻留循环运行\n7 历史行情         8 待核对操作\n9 仅刷新订单       0 退出\n"
    )
    choice = input("选择任务 > ").strip()
    if choice == "0":
        return None
    cmd = choices.get(choice)
    if not cmd:
        raise ValueError("没有这个任务")
    if cmd in {"run", "orders", "refresh", "sell", "watch", "scan"}:
        import ctypes

        if not ctypes.windll.shell32.IsUserAnAdmin():
            # Windows game builds can run elevated. Keep the menu and offline OCR unprivileged.
            params = subprocess.list2cmdline(
                [str(Path(__file__).resolve()), cmd, "--from-menu"]
            )
            rc = ctypes.windll.shell32.ShellExecuteW(
                None, "runas", sys.executable, params, str(ROOT), 1
            )
            if rc <= 32:
                raise Stopped("Windows 未启动实机任务")
            return None
    return [cmd]


def main(argv, *, cfg=None):
    args = parser().parse_args(argv)
    if not BACKGROUND_AVAILABLE and (
        os.environ.get("MERCHANT_PANEL_PRESENTATION") == "1"
        or (isinstance(cfg, dict) and cfg.get("background_run"))
    ):
        raise Stopped(BACKGROUND_DISABLED)
    cfg = policy(cfg)
    if args.command == "inspect":
        if args.image:
            with Image.open(args.image) as im:
                frame = normalize_frame(im)
        elif cfg.get("background_run"):
            from merchant.background import BackgroundGame

            game = BackgroundGame()
            game.open_control()
            frame = game.frame()
        else:
            game = Game()
            game.focus()
            frame = game.frame()
        reader = Reader(OCR())
        state = reader.read(frame)
        if state["scene"] == "unknown":
            state["scene"] = Navigation(None, reader).scene(frame)
        show(state)
        return
    db = Ledger(reset_hour=cfg["day_starts_at_hour"])
    if args.command == "history":
        rows = db.db.execute("SELECT * FROM quotes ORDER BY day DESC,name")
        show(
            [
                {
                    **dict(row),
                    "prior_median": db.median(
                        row["name"], cfg["history_days"], row["day"]
                    ),
                }
                for row in rows
            ]
        )
        return
    if args.command == "pending":
        step("读取待核对流水")
        row = db.pending()
        show(dict(row) if row else [])
        return
    with db.exclusive(), ExitStack() as session:
        if args.command == "resolve":
            db.finish(args.id, args.outcome, "用户在游戏内核对")
            return
        step("连接游戏窗口", "定位客户端并初始化中文识别")
        if cfg.get("background_run"):
            if args.command == "teach":
                raise Stopped("手动录制路线需要前台输入，请先关闭后台运行")
            from merchant.background import BackgroundGame
            # Starting the official launcher may activate it or use foreground
            # controls. A background job only attaches to the existing client.
            try:
                game = BackgroundGame()
            except GameNotRunning as error:
                raise SceneUnavailable("后台任务正在等待游戏。请先从面板启动游戏，再开启后台。") from error
            launched = False
            session.enter_context(game.session())
        else:
            game, launched = attach_game(Game, cfg)
        reader = Reader(OCR())
        if args.command == "teach":
            inputs = {}
            for value in args.input:
                name, amount = value.rsplit("=", 1)
                if not name or int(amount) < 1:
                    raise ValueError("配方项格式为 材料=正整数")
                inputs[name] = int(amount)
            print(
                teach(
                    game,
                    reader,
                    args.item,
                    args.amount,
                    inputs,
                    args.slot,
                    args.need,
                    args.kind,
                )
            )
            return
        try:
            step("检查后台窗口" if cfg.get("background_run") else "切换游戏前台", "等待游戏窗口就绪")
            game.focus()
        except FocusLost:
            if not launched:
                wait_after_focus_loss(game)
        try:
            game.prepare_task(reader, launched=launched)
        except LauncherRequired as required:
            if cfg.get("background_run"):
                raise SceneUnavailable("游戏要求官方启动器。请关闭后台并从面板启动游戏。") from required
            def report(message):
                step("官方启动器接手", message)

            recover_with_launcher(game, reader, required, cfg, report, release=session.close)
            game = type(game)()
            try:
                game.focus()
            except FocusLost:
                report("客户端正在切换窗口，继续等待新窗口就绪")
            try:
                game.prepare_task(reader, launched=True)
            except LauncherRequired:
                raise SceneUnavailable("官方启动器启动后客户端仍要求使用启动器，已停止重复启动") from None
        if cfg.get("background_run") and args.command not in {"run", "watch"}:
            if db.pending():
                Runner(game, reader, db, cfg).reconcile()
            game.verify_world_controls(Navigation(game, reader), gathering=args.command == "gather")
        if args.command == "watch":
            with keep_system_awake():
                return run_daily(
                    game, reader, db, cfg, watch=True, read_food_target=food_target
                )
        if args.command == "run":
            return run_daily(game, reader, db, cfg, watch=False)
        return run_individual_task(game, reader, db, cfg, args)


def finish_submitted_cook(home, batch):
    name, before, amount = batch["item"], batch["before"], batch["count"]
    frame, selected, stock = home.recipe(name)
    if selected != name or stock != before:
        raise ReceiptPending(f"烹饪 {name} 已排产 {amount} 份，原库存 {before}，当前 {stock}；领取仍待核对")
    step("续等原烹饪批次", f"{name} × {amount}，等待原锅完成并领取", state="等待中")
    deadline = time.monotonic() + max(180, amount * 30)
    while time.monotonic() < deadline:
        home.r.check_day()
        ready = home.fac.ready(frame)
        if ready is not None:
            _, after = home.claim_food(frame, selected, before, ready, expected_amount=amount)
            return after - before
        home.g.sleep(0.7)
        frame, _ = home.nav.wait({"kitchen"})
    raise ReceiptPending(f"已排产的 {name} × {amount} 尚未核实领取")


def run_individual_task(game, reader, db, cfg, args):
    first_action = db.last_action_id()
    day = db.day
    resumed = False
    progress = {}
    while True:
        try:
            runner = Runner(game, reader, db, cfg)
            receipts = []
            if args.command != "gather":
                step("检查未完成流水")
                runner.reconcile()
            if resumed:
                if db.day != day:
                    raise GameDayChanged("前台单任务等待期间已换日，已核对未决流水并保留原目标")
                receipts = [(row["kind"], json.loads(row["payload"])) for row in db.db.execute(
                    "SELECT kind,payload FROM actions WHERE id>? AND status='verified' ORDER BY id", (first_action,)
                )]
            return perform_individual_task(args, runner, Home(runner), cfg, progress, receipts)
        except FocusLost:
            wait_after_focus_loss(game)
            resumed = True


def perform_individual_task(args, runner, home, cfg, progress, receipts):
    db = runner.db
    if args.command == "dispatch":
        show(home.dispatch())
        return
    if args.command == "fill-seeds":
        show(home.fill_seeds())
        return
    if args.command in {"collect-buildings", "collect-ranch"}:
        show(
            home.baskets(
                ["building" if args.command == "collect-buildings" else "ranch"]
            )
        )
        return
    if args.command == "cook":
        limit = args.count or cfg.get("food_batch", 8)
        claimed = 0
        if receipts:
            from merchant.food_recipes import configured_recipes, recipe_name
            names = [args.recipe] if args.recipe else configured_recipes(cfg)
            allowed = {recipe_name(name) for name in names}
            claimed = sum(p["amount"] for kind, p in receipts if kind == "food_claim"
                          and (not allowed or recipe_name(p["selected"]) in allowed))
            submitted = next((p for kind, p in reversed(receipts) if kind == "cook"), None)
            if submitted:
                claimed_batch = any(kind == "food_claim" and p.get("selected") == submitted["item"]
                                    and p.get("before") == submitted["before"]
                                    and p.get("amount") == submitted["count"] for kind, p in receipts)
                show(claimed if claimed_batch else claimed + finish_submitted_cook(home, submitted))
                return
            if claimed >= limit:
                show(claimed)
                return
            limit -= claimed
        result = (
            home.cook(args.recipe, limit)
            if args.recipe is not None
            else home.cook_configured(cfg, limit=limit)
        )
        show(result + claimed)
        return
    if args.command == "feed":
        show(home.maintain(cfg, cook_if_needed=False))
        return
    if args.command == "kitchen-day":
        show(home.maintain(cfg))
        return
    if args.command in {"approach", "gather"}:
        field = Field(
            runner.nav, db, avoid_obstacles=cfg["gather_avoid_obstacles"],
            auto_battle=cfg["gather_auto_battle"],
        )
        count = getattr(args, "count", 1)
        if not 1 <= count <= 100:
            raise ValueError("每种材料的采集点数应为 1 到 100")
        for item in [args.item, *getattr(args, "next", [])]:
            stop_at = getattr(args, "stop_at", 3)
            if args.command == "gather":
                show(gather_with_focus_recovery(
                    runner, field, item, count, stop_at, not args.walk
                ))
            else:
                show(field.run(item, False, stop_at, not args.walk))
        return
    if args.command in {"supply-step", "trace", "produce"}:
        if "produced" in progress:
            runner.nav.go("orders")
            show(progress["produced"])
            return
        if args.command == "supply-step" and any(kind in {"craft", "claim", "gather"} for kind, _ in receipts):
            print("本工单的一步补料已由流水核实。", flush=True)
            return
        if getattr(args, "order", None):
            matches = [
                c for c in runner.board()["orders"] if c["name"] == args.order
            ]
            if len(matches) != 1:
                raise Stopped(
                    f"已读到 {len(matches)} 张名为 {args.order} 的订单，无法唯一定位"
                )
            args.slot = matches[0]["slot"] + 1
        state = runner.board(args.slot - 1)
        card = next(
            (c for c in state["orders"] if c["slot"] == args.slot - 1), None
        )
        if not card or len(card["needs"]) < args.need:
            raise Stopped("该卡片或所选材料的数量未识别")
        if getattr(args, "order", None) and card["name"] != args.order:
            raise Stopped("制作前订单位置已改变")
        if identity(card) != progress.setdefault("card", identity(card)):
            raise Stopped("恢复时原订单或材料内容已改变，保留原手工制作目标")
        need = card["needs"][args.need - 1]
        if args.command == "trace":
            path = runner.facility.trace(need)
            (db.base / "last_trace.json").write_text(
                json.dumps(path, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            show(path)
            return
        if args.count < 1:
            raise ValueError("数量必须为正整数")
        if need["have"] >= need["want"]:
            print("所选材料已足量")
            return
        if args.command == "produce":
            order_day = db.day
            try:
                result = runner.fulfill_need(
                    need, limit=args.count, ingredient=args.ingredient,
                    absolute_target=lambda suggested: progress.setdefault("stock_target", suggested),
                )
            except NoUsableSource as exc:
                if (
                    order_day != db.day
                    or db.pending()
                    or need["item"] in runner.routes
                ):
                    raise
                db.remember_unavailable_order_source(
                    order_day,
                    json.dumps(identity(card), ensure_ascii=False),
                    card["slot"],
                    need,
                )
                runner.nav.go("orders")
                print(
                    f"{exc}。已保留原卡信息，自动处理订单时优先免费刷新。",
                    flush=True,
                )
                return
            progress["produced"] = result
            runner.nav.go("orders")
            show(result)
            return
        print(
            runner.facility.supply(need, cfg["production_wait_seconds"], args.count)
        )
        show(runner.read())
        return
    limit = getattr(args, "limit", None)
    finished = sum(kind == args.command for kind, _ in receipts)
    if limit is not None and args.command in {"sell", "refresh"}:
        if limit < 1:
            raise ValueError("交易或刷新次数必须为正整数")
        if finished >= limit:
            show({"已核实": finished, "上限": limit})
            return
        limit -= finished
    if args.command in {"orders", "refresh"}:
        state = runner.orders(
            refresh_only=args.command == "refresh",
            refresh_limit=limit,
        )
        report_orders(state, cfg)
    if args.command in {"sell", "scan"}:
        if args.command == "sell" and not cfg.get("daily_orders", True):
            runner.unsolved = runner.sale_reservations()
        report = runner.market(
            bool(runner.unsolved),
            execute=args.command != "scan",
            only=getattr(args, "only", None),
            limit=limit,
        )
        if args.command == "sell" and finished:
            report["sold"] = finished + report.get("sold", 0)
        show(report)
    return


if __name__ == "__main__":
    interactive = len(sys.argv) == 1
    child = "--from-menu" in sys.argv
    try:
        argv = (
            menu() if interactive else [a for a in sys.argv[1:] if a != "--from-menu"]
        )
        if argv:
            from merchant.updater import application_session

            with application_session(ROOT):
                main(argv)
    except (
        RuntimeError,
        ValueError,
        OSError,
        KeyError,
        IndexError,
        StopIteration,
        KeyboardInterrupt,
    ) as err:
        data = ROOT / "data"
        data.mkdir(exist_ok=True)
        message = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {type(err).__name__}  {err}"
        (data / "last_error.txt").write_text(message, encoding="utf-8")
        print(f"任务停止 · {err}", file=sys.stderr, flush=True)
        if interactive or child:
            input("按回车关闭")
        sys.exit(1)
    if child:
        input("任务结束，按回车关闭")
