#!/bin/zsh
game_directory="${0:A:h}"
if [[ -f "$game_directory/launcher.py" && -f "$game_directory/dist/index.html" ]]; then
  # The launcher is inside the game folder.
elif [[ -f "$game_directory/pokemon-duel/launcher.py" && -f "$game_directory/pokemon-duel/dist/index.html" ]]; then
  # The launcher is next to the game folder (for example, on the Desktop).
  game_directory="$game_directory/pokemon-duel"
else
  print '找不到游戏文件。请把这个启动文件放进 pokemon-duel 文件夹，或放在该文件夹旁边。'
  print '按回车关闭此窗口。'
  read
  exit 1
fi
cd -- "$game_directory" || exit 1
launcher_tty=''
if [[ "$TERM_PROGRAM" == 'Apple_Terminal' && -t 0 ]]; then
  launcher_tty="$(tty)"
  mkdir -p -- "$game_directory/.runtime"
  # Terminal may restore old, idle game windows when it first opens.
  /usr/bin/osascript "$game_directory/tools/close-duplicate-terminal.applescript" "$launcher_tty" restored </dev/null > /dev/null 2>> "$game_directory/.runtime/duplicate-close.log" &!
fi
python3 launcher.py --reuse-exit-code 20
launcher_status=$?
if [[ $launcher_status -eq 20 ]]; then
  if [[ "$launcher_tty" == /dev/tty* ]]; then
    # Close only this duplicate's idle tab, after the command shell has exited.
    /usr/bin/osascript "$game_directory/tools/close-duplicate-terminal.applescript" "$launcher_tty" duplicate </dev/null > /dev/null 2>> "$game_directory/.runtime/duplicate-close.log" &!
  fi
  exit 0
fi
if [[ $launcher_status -ne 0 ]]; then
  print '启动未完成，按回车关闭此窗口。'
  read
fi
