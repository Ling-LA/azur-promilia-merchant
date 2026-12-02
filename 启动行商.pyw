"""Start the Windows dashboard without creating a console."""

import ctypes
import os
import sys


if __name__ == "__main__":
    try:
        from merchant.runtime import ready_for_dashboard

        updated = sys.argv[1:] == ["--updated"]
        if sys.argv[1:] == ["--setup"]:
            from merchant.runtime import prepare

            prepare(updated=os.environ.get("MERCHANT_UPDATED") == "1")
        elif ready_for_dashboard(updated):
            from merchant.ui_startup import launch_dashboard

            launch_dashboard(updated=updated)
    except Exception as error:
        ctypes.windll.user32.MessageBoxW(
            None, f"管理界面启动失败。\n\n{error}", "家园行商", 0x10
        )
        raise SystemExit(1) from error
