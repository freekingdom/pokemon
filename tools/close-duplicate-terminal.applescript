on run arguments
    if (count of arguments) is not 1 then return
    set launcherTTY to item 1 of arguments
    if launcherTTY does not start with "/dev/tty" then return
    -- Wait for the duplicate .command and its login shell to exit first.
    repeat 30 times
        delay 0.1
        tell application "Terminal"
            repeat with terminalWindow in windows
                repeat with terminalTab in tabs of terminalWindow
                    if tty of terminalTab is launcherTTY then
                        if not busy of terminalTab then
                            if (count of tabs of terminalWindow) is 1 then
                                close terminalWindow saving no
                            else
                                close terminalTab saving no
                            end if
                            return
                        end if
                    end if
                end repeat
            end repeat
        end tell
    end repeat
end run
