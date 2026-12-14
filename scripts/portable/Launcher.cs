using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

static class Launcher
{
    static void Msg(string text)
    {
        MessageBox.Show(text, "LiveSubtitle", MessageBoxButtons.OK, MessageBoxIcon.Warning);
    }

    static string Quote(string a)
    {
        if (a.Length > 0 && a.IndexOfAny(new[] { ' ', '\t', '\n', '\v', '"' }) < 0) return a;
        var sb = new StringBuilder("\"");
        int bs = 0;
        foreach (char c in a)
        {
            if (c == '\\') { bs++; continue; }
            if (c == '"') { sb.Append('\\', bs * 2 + 1); sb.Append('"'); }
            else { sb.Append('\\', bs); sb.Append(c); }
            bs = 0;
        }
        sb.Append('\\', bs * 2);
        sb.Append('"');
        return sb.ToString();
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern uint GetLongPathName(string shortPath, StringBuilder longPath, uint bufSize);

    static string LongPath(string p)
    {
        try
        {
            var sb = new StringBuilder(1024);
            uint n = GetLongPathName(p, sb, (uint)sb.Capacity);
            if (n > 0 && n < sb.Capacity) return sb.ToString();
        }
        catch { }
        return p;
    }

    static string WithSlash(string p)
    {
        return p.EndsWith("\\") ? p : p + "\\";
    }

    [STAThread]
    static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        bool isDriveRoot = root.Length <= 3;
        if (!isDriveRoot) root = root.TrimEnd('\\', '/');
        string bundleDir = isDriveRoot ? root : root.TrimEnd('\\', '/');
        string temp = WithSlash(LongPath(Path.GetTempPath()));
        if (WithSlash(LongPath(root)).StartsWith(temp, StringComparison.OrdinalIgnoreCase))
        {
            Msg("請先把整個 zip 解壓縮到一般資料夾（例如 C:\\LiveSubtitle），再從那裡開啟 LiveSubtitle.exe。\n\n目前是在暫存資料夾裡執行，常見原因是直接在 zip 或解壓縮軟體的預覽裡雙擊。");
            return 1;
        }
        string py = Path.Combine(root, "runtime", "pythonw.exe");
        if (!File.Exists(py))
        {
            Msg("找不到 runtime 資料夾。請完整解壓縮整個 zip，不要只把 LiveSubtitle.exe 拿出來。");
            return 1;
        }
        var sb = new StringBuilder("-m livesub");
        foreach (string a in args) sb.Append(' ').Append(Quote(a));
        var psi = new ProcessStartInfo(py, sb.ToString());
        psi.UseShellExecute = false;
        psi.WorkingDirectory = root;
        psi.EnvironmentVariables["LIVESUB_BUNDLE_DIR"] = bundleDir;
        psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        psi.EnvironmentVariables.Remove("PYTHONPATH");
        psi.EnvironmentVariables.Remove("PYTHONHOME");
        Process proc;
        try { proc = Process.Start(psi); }
        catch (Exception e)
        {
            Msg("無法啟動程式：" + e.Message);
            return 1;
        }
        if (proc.WaitForExit(8000) && proc.ExitCode != 0)
        {
            Msg("即時字幕啟動失敗（錯誤碼 " + proc.ExitCode + "）。請執行資料夾裡的 debug-console.cmd 查看原因，或把畫面截圖給維護者。");
            return 1;
        }
        return 0;
    }
}