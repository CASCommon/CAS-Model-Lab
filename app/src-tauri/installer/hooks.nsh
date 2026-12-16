; Our additions to Tauri's installer script. They run first, when it installs and when it uninstalls.

; Tauri's script closes a running app right before it touches the files. The app's Python ends a moment later, and
; until then Windows refuses to replace or delete its files. So the app is closed here already, and then we wait.
!macro CloseAppAndWait
  !insertmacro CheckIfAppIsRunning "$INSTDIR\${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  Push $0
  Push $1
  StrCpy $0 0
  ${DoWhile} $0 < 60
    ${IfNot} ${FileExists} "$INSTDIR\python\python.exe"
      ${ExitDo}
    ${EndIf}
    ClearErrors
    FileOpen $1 "$INSTDIR\python\python.exe" a ; fails as long as the program runs, and changes nothing
    ${IfNot} ${Errors}
      FileClose $1
      ${ExitDo}
    ${EndIf}
    IntOp $0 $0 + 1
    Sleep 250
  ${Loop}
  ClearErrors
  Pop $1
  Pop $0
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro CloseAppAndWait
  ; Packages of an older version must not mix with the new ones. The program's own file shows that this folder is
  ; ours: somebody could choose a folder that has another Python in it.
  ${If} ${FileExists} "$INSTDIR\${MAINBINARYNAME}.exe"
    RMDir /r "$INSTDIR\python"
  ${EndIf}
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro CloseAppAndWait
!macroend
