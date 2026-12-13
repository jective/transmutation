; TRANSMUTATION — Inno Setup installer (Windows)
; Copyright (C) 2026 Aidan McDonald
; SPDX-License-Identifier: GPL-3.0-or-later
;
; Wraps the PyInstaller ONEDIR output at dist\transmutation\ into
; transmutation-<version>-setup.exe.
;
; Build (on Windows, after `python build\build.py`):
;     ISCC.exe build\transmutation.iss
; CI does exactly that — see .github/workflows/windows-build.yml.
;
; ─────────────────────────────────────────────────────────────────────────────
; WHY THIS IS A PER-USER INSTALL
;
; ⚠ CORRECTED 2026-08-12. This block used to say that presets.py resolved
; PRESET_DIR from __file__ into the install tree, which would make preset
; saves fail under Program Files. In frozen builds, presets now live
; in the user's configuration directory. The path calculation was
; fixed (2026-08-06) and now does exactly what the old comment recommended:
;
;     if getattr(sys, 'frozen', False):
;         PRESET_DIR = str(_app_settings._user_config_dir() / 'presets')
;
; Verified against a real frozen build: PRESET_DIR resolves to
; %APPDATA%\TRANSMUTATION\presets, OUTSIDE the install tree. The write-
; permission argument for a per-user install no longer applies.
;
; PrivilegesRequired=lowest is KEPT, on its own merits rather than the old
; borrowed ones: a play-test build should install without a UAC prompt or
; admin rights, and {autopf} then resolves to
; %LOCALAPPDATA%\Programs\TRANSMUTATION.
;
; Raising it is now a product decision rather than a correctness one — but note
; that an all-users install still wants checking against anything else the app
; writes beside its own code before it would be safe.
; ─────────────────────────────────────────────────────────────────────────────

; AppVersion / AppVerName / AppSetupBaseName are GENERATED into version.iss by
; build\build.py, from engine\config.py's APP_VERSION. They used to be literals
; right here, and on the night the beta was tagged they still said 0.91-dev
; while the app said 0.95-beta — one ISCC away from an installer that named
; itself after the previous release in Add/Remove Programs.
;
; If this include fails, you have not run `python build\build.py` yet. That
; failure is deliberate and is the point: the alternative to a loud missing
; file is a quiet wrong version number.
#include "version.iss"

#define AppName        "TRANSMUTATION"
#define AppPublisher   "Jective"
#define AppURL         "https://github.com/jective/transmutation"
#define AppExeName     "transmutation.exe"

[Setup]
AppId={{7C1F5B84-3E2A-4D91-9E77-TRANSMUTATION}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppVerName}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; See the header: lowest privileges is what makes {autopf} resolve to a
; per-user, WRITABLE location. Do not raise this without first moving
; PRESET_DIR out of the install tree.
PrivilegesRequired=lowest
OutputDir=..\dist
; The full release name, not the dotted-numeric AppVersion — so the file is
; `transmutation-v0.95-beta-setup.exe`, not `...-v0.95.0-dev-setup.exe`.
OutputBaseFilename={#AppSetupBaseName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible
LicenseFile=..\LICENSE
UninstallDisplayName={#AppVerName}
; The "Seam" mark. SetupIconFile brands setup.exe itself; UninstallDisplayIcon
; is what Add/Remove Programs shows beside the entry — without it Windows falls
; back to a generic box even though the app exe carries the icon. Both point at
; the same 7-size .ico that build.py's PyInstaller step embeds in the exe, so
; installer, app, shortcut and uninstall entry cannot drift apart.
SetupIconFile=transmutation.ico
UninstallDisplayIcon={app}\{#AppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; \
    GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
; The whole PyInstaller onedir tree. recursesubdirs picks up _internal\,
; templates\, static\, presets\ and the bundled scientific stack.
Source: "..\dist\transmutation\*"; DestDir: "{app}"; \
    Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}";            Filename: "{app}\{#AppExeName}"
; Debug entry. transmutation.exe is windowed, so when it fails to start
; there is nothing on screen to read. The SAME exe with --debug allocates a
; console and prints the banner, werkzeug's log and any traceback live — it is
; the FIRST thing to ask a tester to run when "it won't open".
;
; Deliberately a flag on the one binary, not a second executable: a separate
; console EXE was built and measured at +34 MB on the installer (each EXE
; embeds its own PYZ), which is not worth paying on every download for a
; diagnostic. Output from a NORMAL launch still lands in
; %APPDATA%\TRANSMUTATION\transmutation.log.
Name: "{group}\{#AppName} (debug console)"; Filename: "{app}\{#AppExeName}"; \
    Parameters: "--debug"
Name: "{group}\Uninstall {#AppName}";  Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}";      Filename: "{app}\{#AppExeName}"; \
    Tasks: desktopicon

[Run]
; The app starts a local Flask server and opens the browser itself, so there
; is nothing to show but the console window. nowait so the installer closes.
Filename: "{app}\{#AppExeName}"; \
    Description: "Launch {#AppName}"; \
    Flags: nowait postinstall skipifsilent

; [UninstallDelete] — REMOVED 2026-08-12.
;
; This section used to carry:
;
;     Type: filesandordirs; Name: "{app}\presets"
;
; with a comment claiming user presets lived there and that "uninstalling takes
; the presets with it". Both were false by the time they were read:
;
;   * {app}\presets NEVER EXISTS. PyInstaller onedir puts bundled data under
;     _internal\, so the shipped factory presets install to
;     {app}\_internal\presets\factory. Verified against a real build — there is
;     no top-level presets\ directory to delete. The directive was a no-op.
;   * USER presets are written to %APPDATA%\TRANSMUTATION\presets (see the
;     header), which this never touched and should not touch.
;
; Deliberate behaviour now: uninstalling removes the program and LEAVES user
; presets and settings.json in %APPDATA%\TRANSMUTATION. That is the normal
; Windows convention for user-authored content, and it means reinstalling or
; upgrading keeps a tester's saved work. The cost is that a full manual purge
; needs that folder deleted by hand — say so in the release notes rather than
; silently destroying saved presets on uninstall.
