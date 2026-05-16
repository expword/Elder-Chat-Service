# debug_control.py

import sys
import datetime

# 可通过环境变量或代码开关控制是否输出DEBUG信息
DEBUG_MODE = True

def debug_print(*args, **kwargs):
    """
    打印带有时间戳的DEBUG信息，只有DEBUG_MODE为True时才输出。
    """
    if DEBUG_MODE:
        time_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"[DEBUG][{time_str}]", *args, **kwargs, file=sys.stderr)
