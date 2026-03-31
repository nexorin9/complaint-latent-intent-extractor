"""支持 python -m src 方式运行的入口"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
