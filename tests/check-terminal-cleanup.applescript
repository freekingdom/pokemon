on run arguments
    set policy to load script POSIX file (item 1 of arguments)
    set launcherTTY to "/dev/ttys100"
    set oldGameTitle to "wangmenglian — 启动宝可梦对战.command — -zsh — 80×24"
    -- Seven restored game windows must all be eligible for cleanup.
    repeat with n from 1 to 7
        set oldTTY to "/dev/ttys00" & (n as text)
        if not (policy's shouldCloseTab(oldTTY, false, "", oldGameTitle, 1, launcherTTY, false)) then error "Restored game window was missed"
    end repeat
    if policy's shouldCloseTab(launcherTTY, false, "", oldGameTitle, 1, launcherTTY, false) then error "Current startup tab must stay"
    if policy's shouldCloseTab("/dev/ttys200", true, "", oldGameTitle, 1, launcherTTY, false) then error "Running game service must stay"
    if policy's shouldCloseTab("/dev/ttys201", false, "", "Research terminal", 1, launcherTTY, false) then error "Unrelated terminal must stay"
    if policy's shouldCloseTab("/dev/ttys202", false, "", oldGameTitle, 3, launcherTTY, false) then error "Window title cannot identify unrelated tabs"
    if not (policy's shouldCloseTab("/dev/ttys203", false, "启动宝可梦对战.command", oldGameTitle, 3, launcherTTY, false)) then error "Explicitly marked game tab was missed"
    if policy's shouldCloseTab("invalid", false, "启动宝可梦对战.command", oldGameTitle, 1, launcherTTY, true) then error "Invalid TTY must stay"
    if policy's shouldCloseTab(launcherTTY, true, "", oldGameTitle, 1, launcherTTY, true) then error "Duplicate tab cannot close while still busy"
    if not (policy's shouldCloseTab(launcherTTY, false, "", oldGameTitle, 1, launcherTTY, true)) then error "Completed duplicate tab must close"
    return "15 cleanup policy cases passed; no Terminal windows were accessed."
end run
