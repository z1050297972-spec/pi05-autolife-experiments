"""生成坐标、模型、控制和回读复盘，支持本地目录和原有远端回传参数。"""

from inference.workstation.rollout_report import main

from . import build_report

if __name__ == "__main__":
    main(build_report)
