Option Explicit
Dim shell, files, entry, outcome, quote
Set shell = CreateObject("WScript.Shell")
Set files = CreateObject("Scripting.FileSystemObject")
shell.CurrentDirectory = files.GetParentFolderName(WScript.ScriptFullName)
shell.Environment("Process")("MERCHANT_WINDOWLESS") = "1"
entry = files.BuildPath(shell.CurrentDirectory, files.GetBaseName(WScript.ScriptFullName) & ".cmd")
quote = Chr(34)
outcome = shell.Run(shell.ExpandEnvironmentStrings("%ComSpec%") & " /d /s /c " & quote & quote & entry & quote & quote, 0, True)
If outcome <> 0 Then MsgBox "Windows setup did not finish. Open the accompanying .cmd file to view the installer output.", vbExclamation, "Azur Promilia"
