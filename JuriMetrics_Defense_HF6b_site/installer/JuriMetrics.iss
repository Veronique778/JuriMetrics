; Optional Windows installer: run BUILD_JURIMETRICS_NATIVE_EXE_WINDOWS.bat first.
#define AppName "JuriMetrics Desktop"
#define AppVersion "19.0"
[Setup]
AppId={{A1EAB9D1-DB0C-40AC-84FC-80C22A5A4F97}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\JuriMetrics
DefaultGroupName=JuriMetrics
OutputDir=..\dist
OutputBaseFilename=JuriMetrics_Setup_19
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
WizardStyle=modern
UninstallDisplayIcon={app}\JuriMetricsNative.exe
[Files]
Source: "..\dist\JuriMetricsNative.exe"; DestDir: "{app}"; Flags: ignoreversion
[Icons]
Name: "{group}\JuriMetrics"; Filename: "{app}\JuriMetricsNative.exe"
Name: "{userdesktop}\JuriMetrics"; Filename: "{app}\JuriMetricsNative.exe"; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Створити ярлик на робочому столі"; GroupDescription: "Ярлики:"
[Run]
Filename: "{app}\JuriMetricsNative.exe"; Description: "Запустити JuriMetrics"; Flags: nowait postinstall skipifsilent
