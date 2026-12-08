-- Pure policy: only an idle, positively identified game tab can be closed.
on shouldCloseTab(tabTTY, tabBusy, tabTitle, windowTitle, tabCount, launcherTTY, closeLauncher)
    if tabTTY does not start with "/dev/tty" then return false
    if tabBusy then return false
    if tabTTY is launcherTTY then return closeLauncher
    if tabTitle contains "启动宝可梦对战.command" then return true
    -- Restored single-tab windows retain the old command name in their title.
    -- A window title alone cannot identify other tabs in a multi-tab window.
    if tabCount is 1 and windowTitle contains "启动宝可梦对战.command" then return true
    return false
end shouldCloseTab

on run arguments
    if (count of arguments) < 1 then return
    set launcherTTY to item 1 of arguments
    if launcherTTY does not start with "/dev/tty" then return
    set closeLauncher to true
    if (count of arguments) > 1 then
        if item 2 of arguments is "restored" then
            set closeLauncher to false
        else if item 2 of arguments is not "duplicate" then
            return
        end if
    end if
    -- Restoration may finish after the command has started. Retry briefly.
    repeat 30 times
        delay 0.1
        tell application "Terminal"
            repeat with windowIndex from (count of windows) to 1 by -1
                try
                    set terminalWindow to window windowIndex
                    set windowTitle to name of terminalWindow
                    set tabCount to count of tabs of terminalWindow
                    repeat with tabIndex from tabCount to 1 by -1
                        set terminalTab to tab tabIndex of terminalWindow
                        set tabTTY to tty of terminalTab
                        set tabBusy to busy of terminalTab
                        set tabTitle to custom title of terminalTab
                        if my shouldCloseTab(tabTTY, tabBusy, tabTitle, windowTitle, tabCount, launcherTTY, closeLauncher) then
                            if tabCount is 1 then
                                close terminalWindow saving no
                            else
                                close terminalTab saving no
                            end if
                            if tabTTY is launcherTTY then return
                        end if
                    end repeat
                on error errorMessage number errorNumber
                    -- A window may disappear on its own. Permission errors must be logged.
                    if errorNumber is -1743 then error errorMessage number errorNumber
                end try
            end repeat
        end tell
    end repeat
end run
