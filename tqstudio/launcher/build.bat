@echo off
rem Builds tqstudio.exe in the repository root from tqstudio_launcher.cs with the C# compiler of the .NET Framework
rem (part of Windows: nothing to install).
set CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe
if not exist "%CSC%" set CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe
"%CSC%" /nologo /target:exe /optimize+ /out:"%~dp0..\..\tqstudio.exe" "%~dp0tqstudio_launcher.cs"
