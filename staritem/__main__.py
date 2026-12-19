#!/usr/bin/env python3
"""`python -m staritem` 入口：有 `cli` 子命令时走命令行，否则开图形界面。"""
import sys

from . import cli, gui


def main():
    argv = sys.argv[1:]
    if argv and argv[0] in ("cli", "--cli"):
        raise SystemExit(cli.main(argv[1:]))
    if argv and argv[0] in ("adv", "advanced", "adv-cli"):
        from . import advanced_cli

        raise SystemExit(advanced_cli.main(argv[1:]))
    if argv and argv[0] in ("--help", "-h", "help"):
        print(
            "StarItem（Linux 移植版）\n\n"
            "  用法一：python -m staritem                            打开图形界面\n"
            "  用法二：python -m staritem cli \"红宝石镐\"               简明命令行\n"
            "  用法三：python -m staritem adv generate \"红宝石镐\"      高级命令行（详细参数 + 风格保留）\n"
            "  用法四：python -m staritem gui                        打开图形界面\n"
        )
        return
    if argv and argv[0] == "gui":
        gui.main(argv[1:])
    else:
        gui.main(argv)


if __name__ == "__main__":
    main()