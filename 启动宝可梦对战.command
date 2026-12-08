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
python3 launcher.py
if [[ $? -ne 0 ]]; then
  print '启动未完成，按回车关闭此窗口。'
  read
fi
