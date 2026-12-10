// tqstudio.exe: starts the tqstudio web app on this pc with the right Python and opens it in the browser.
//
// The exe lives in the repository root. The Python is the first of these that exists and has the app's packages
// (tensorquant, fastapi, uvicorn): the `python:` list of tqstudio/config.yaml (one interpreter per machine), the
// environment variable TQSTUDIO_PYTHON, then the usual places of the tqenv venv. The app runs in this console window
// (its log): close the window to stop it. If the app already answers on the port, only the browser is opened.
//
// Build (no install needed, the C# compiler of the .NET Framework is part of Windows): tqstudio\launcher\build.bat

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Threading;

class TqstudioLauncher
{
    const int Port = 8010;

    static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string url = "http://localhost:" + Port;
        Console.Title = "tqstudio";
        if (Answers(url))
        {
            Console.WriteLine("tqstudio is already running: opening " + url);
            Open(url);
            return 0;
        }

        List<string> tried = new List<string>();
        string python = null;
        foreach (string candidate in Candidates(root))
        {
            if (tried.Contains(candidate)) continue;
            tried.Add(candidate);
            if (!File.Exists(candidate)) { Console.WriteLine("  not found:   " + candidate); continue; }
            if (!HasPackages(candidate, root)) { Console.WriteLine("  no packages: " + candidate); continue; }
            python = candidate;
            break;
        }
        if (python == null)
        {
            Console.WriteLine();
            Console.WriteLine("No Python with tensorquant, fastapi and uvicorn found. Add this pc's interpreter to the");
            Console.WriteLine("`python:` list of tqstudio\\config.yaml, or set TQSTUDIO_PYTHON to it.");
            Console.WriteLine("Press Enter to close.");
            Console.ReadLine();
            return 1;
        }

        Console.WriteLine("Python: " + python);
        ProcessStartInfo info = new ProcessStartInfo(python, "-m tqstudio --port " + Port);
        info.WorkingDirectory = root;
        info.UseShellExecute = false;                       // same console: the app's log is shown here
        info.EnvironmentVariables["TF_ENABLE_ONEDNN_OPTS"] = "0";
        info.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        Process app = Process.Start(info);

        Thread opener = new Thread(delegate ()
        {
            for (int i = 0; i < 180 && !app.HasExited; i++)        // up to 90 s (TensorFlow loads first)
            {
                if (Answers(url)) { Open(url); return; }
                Thread.Sleep(500);
            }
        });
        opener.IsBackground = true;
        opener.Start();
        app.WaitForExit();
        if (app.ExitCode != 0)
        {
            Console.WriteLine();
            Console.WriteLine("tqstudio stopped with exit code " + app.ExitCode + ". Press Enter to close.");
            Console.ReadLine();
        }
        return app.ExitCode;
    }

    // The interpreters to try, in order.
    static IEnumerable<string> Candidates(string root)
    {
        foreach (string p in ConfigPythons(Path.Combine(root, "tqstudio\\config.yaml"))) yield return p;
        string env = Environment.GetEnvironmentVariable("TQSTUDIO_PYTHON");
        if (!string.IsNullOrEmpty(env)) yield return env;
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        yield return Path.Combine(local, "Programs\\tqenv\\Scripts\\python.exe");
        yield return "C:\\dev\\virtual_envs\\tqenv\\Scripts\\python.exe";
        yield return Path.Combine(root, ".venv\\Scripts\\python.exe");
        yield return Path.Combine(root, "venv\\Scripts\\python.exe");
    }

    // The entries of the `python:` list of the config (without comments and `current`).
    static List<string> ConfigPythons(string path)
    {
        List<string> list = new List<string>();
        if (!File.Exists(path)) return list;
        bool inList = false;
        foreach (string raw in File.ReadAllLines(path))
        {
            string line = raw.TrimEnd();
            if (!line.StartsWith(" ") && !line.StartsWith("-")) inList = line.StartsWith("python:");
            else if (inList && line.TrimStart().StartsWith("- "))
            {
                string value = line.TrimStart().Substring(2);
                int hash = value.IndexOf(" #");
                if (hash >= 0) value = value.Substring(0, hash);
                value = value.Trim().Trim('"', '\'');
                if (value.Length > 0 && value != "current") list.Add(value);
            }
        }
        return list;
    }

    // The interpreter has the app's packages (found without importing them: a second or two).
    static bool HasPackages(string python, string root)
    {
        try
        {
            ProcessStartInfo info = new ProcessStartInfo(python,
                "-c \"import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('tensorquant', 'fastapi', 'uvicorn')) else 1)\"");
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardOutput = true;
            info.RedirectStandardError = true;
            Process p = Process.Start(info);
            if (!p.WaitForExit(30000)) { p.Kill(); return false; }
            return p.ExitCode == 0;
        }
        catch (Exception) { return false; }
    }

    static bool Answers(string url)
    {
        try
        {
            HttpWebRequest request = (HttpWebRequest)WebRequest.Create(url);
            request.Proxy = null;                            // localhost: never through the system proxy
            request.Timeout = 5000;
            using (WebResponse response = request.GetResponse()) { return true; }
        }
        catch (Exception) { return false; }
    }

    static void Open(string url)
    {
        try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
        catch (Exception e) { Console.WriteLine("Open " + url + " in the browser (" + e.Message + ")"); }
    }
}
