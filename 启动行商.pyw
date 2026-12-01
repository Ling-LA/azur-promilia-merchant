"""Start the Windows dashboard without creating a console."""

import ctypes
import sys


if __name__ == "__main__":
    try:
        from merchant.ui_startup import launch_dashboard

        launch_dashboard(updated=sys.argv[1:] == ["--updated"])
    except Exception as error:
        ctypes.windll.user32.MessageBoxW(
            None, f"管理界面启动失败。\n\n{error}", "家园行商", 0x10
        )
        raise SystemExit(1) from error
