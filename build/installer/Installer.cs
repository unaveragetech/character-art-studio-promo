// Character Art Studio installer: a custom-painted, animated setup program.
// The payload is a zip64 archive (CharacterArtStudio.pak next to this exe, or appended to the exe itself for small builds).
// First run: welcome -> location (drive tiles, custom library folder) -> review (what is installed and why) -> animated install -> done.
// Later runs: starts the installed app. "--silent <dir>" installs without a window; "--setup" forces the wizard.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

static class Info
{
    public static string Stamp, Version; public static long TotalBytes; public static int Files;
    public static void Load()
    {
        using (var s = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.info"))
        using (var r = new StreamReader(s))
        { Stamp = r.ReadLine(); Version = r.ReadLine(); TotalBytes = long.Parse(r.ReadLine()); Files = int.Parse(r.ReadLine()); }
    }
}

class Hit { public Rectangle R; public string Id; }
class Dot { public float X, Y, VX, VY, S, Ph; }
class Conf { public float X, Y, VX, VY, Rot, VR, S; public Color C; }
class DriveTile { public string Root, Label; public long Free, Total; }

class Setup : Form
{
    const string AppName = "Character Art Studio";
    const string RegKey = @"Software\CharacterArtStudio";
    const string MainExe = "CharacterArtStudio.exe";
    const int W = 920, H = 600, RAIL = 236;

    // ---- phases (what is being installed, and why)
    static readonly string[] PName = { "Studio application", "AI engine", "Image model", "Animation model", "Voice engine", "Cutout and helpers" };
    static readonly string[] PSub = { "Interface, library and tools", "PyTorch + CUDA runtime", "DreamShaper 8 + Hyper-SD", "AnimateDiff-Lightning", "Kokoro + Qwen3-ASR", "ISNet, upscaler, faces" };
    static readonly string[] PShort = {
        "Interface, project library and tools", "PyTorch + CUDA: runs every model on your GPU", "DreamShaper 8 + Hyper-SD: about 0.4 s per image",
        "AnimateDiff-Lightning: living shots, smooth transitions", "Kokoro voices and the Qwen3-ASR listener, on the CPU", "ISNet cutouts, 4x upscaler, face detector" };
    static readonly string[] PWhy = {
        "The studio itself: the interface, your project library and the tools that tie everything together.",
        "PyTorch with CUDA. This is what runs every model on your graphics card, so your art never leaves this PC.",
        "DreamShaper 8 with a Hyper-SD speed boost paints characters and scenes in roughly 0.4 seconds per image.",
        "AnimateDiff-Lightning adds motion: keyframes become living shots and transitions stay smooth.",
        "Kokoro gives every character a voice (54 voices, 14 emotions); Qwen3-ASR listens back and fixes unclear lines.",
        "ISNet cuts subjects out of backgrounds, Real-ESRGAN upscales, and YuNet finds faces for the detail pass."};
    static readonly Color[] PCol = { Color.FromArgb(129, 140, 248), Color.FromArgb(251, 146, 60), Color.FromArgb(167, 139, 250), Color.FromArgb(34, 211, 238), Color.FromArgb(244, 114, 182), Color.FromArgb(52, 211, 153) };
    const int NP = 6;

    static int Classify(string n)
    {
        if (n.StartsWith("hf/hub/models--ByteDance--AnimateDiff")) return 3;
        if (n.StartsWith("hf/hub/models--Qwen--Qwen3-ASR") || n.StartsWith("models/voice/")) return 4;
        if (n.StartsWith("hf/")) return 2;
        if (n.StartsWith("models/")) return 5;
        if (n.StartsWith("_internal/torch/") || n.StartsWith("_internal/nvidia/") || n.StartsWith("_internal/torch\\")) return 1;
        return 0;
    }

    // ---- theme
    static readonly Color Ink = Color.FromArgb(244, 245, 255), Dim = Color.FromArgb(160, 166, 200), Faint = Color.FromArgb(104, 110, 150);
    static readonly Color Acc = Color.FromArgb(124, 92, 255), Acc2 = Color.FromArgb(0, 212, 255), Good = Color.FromArgb(52, 211, 153), Bad = Color.FromArgb(248, 113, 113), Warn = Color.FromArgb(251, 191, 36);
    Font fTitle, fH1, fH2, fBody, fSmall, fBig, fMono;

    // ---- state
    int page = 0; double pageT = 1; float sc = 1f; double t = 0; readonly Random rnd = new Random();
    readonly List<Dot> dots = new List<Dot>(); readonly List<Conf> confetti = new List<Conf>();
    List<Hit> hits = new List<Hit>(), nextHits = new List<Hit>();
    string hover = ""; Point mouse = new Point(-1, -1);
    System.Windows.Forms.Timer tmr;
    TextBox txtDir, txtLib;
    string installDir, libDir; bool customLib, optDesktop = true, optMenu = true, optLaunch = true, createdDir, showLog = true;
    List<DriveTile> drives = new List<DriveTile>();
    long[] phaseTotal = new long[NP]; volatile bool scanned; int scanFiles;

    // ---- install progress (written by the worker, read by paint)
    Thread worker; volatile bool cancel, finished, failed; string error;
    long done; long[] phaseDone = new long[NP]; volatile int curPhase = -1; string curFile = ""; double speed;
    readonly Stopwatch clock = new Stopwatch(); readonly List<string> log = new List<string>(); readonly object lk = new object();
    string finishStep = ""; double shownFrac = 0, doneAnim = 0; List<string> written = new List<string>();

    [DllImport("user32.dll")] static extern bool ReleaseCapture();
    [DllImport("user32.dll")] static extern IntPtr SendMessage(IntPtr h, int m, int w, int l);
    [DllImport("user32.dll")] static extern bool SetProcessDPIAware();

    public Setup(string existingDir)
    {
        FormBorderStyle = FormBorderStyle.None; StartPosition = FormStartPosition.CenterScreen; Text = AppName + " Setup"; BackColor = Color.FromArgb(12, 13, 28);
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        using (var g = CreateGraphics()) sc = g.DpiX / 96f;
        ClientSize = new Size((int)(W * sc), (int)(H * sc));
        try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }
        fTitle = new Font("Segoe UI Light", 40f, FontStyle.Regular, GraphicsUnit.Pixel);
        fH1 = new Font("Segoe UI Semibold", 24f, FontStyle.Regular, GraphicsUnit.Pixel); fH2 = new Font("Segoe UI Semibold", 15f, FontStyle.Regular, GraphicsUnit.Pixel);
        fBody = new Font("Segoe UI", 14f, FontStyle.Regular, GraphicsUnit.Pixel); fSmall = new Font("Segoe UI", 12f, FontStyle.Regular, GraphicsUnit.Pixel);
        fBig = new Font("Segoe UI Light", 46f, FontStyle.Regular, GraphicsUnit.Pixel); fMono = new Font("Consolas", 12f, FontStyle.Regular, GraphicsUnit.Pixel);
        for (int i = 0; i < 70; i++) dots.Add(NewDot(true));
        installDir = existingDir ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "CharacterArtStudio");
        libDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "CharacterArtStudio Library");
        txtDir = MakeBox(installDir); txtLib = MakeBox(libDir);
        txtDir.TextChanged += delegate { installDir = txtDir.Text; };
        txtLib.TextChanged += delegate { libDir = txtLib.Text; };
        RefreshDrives();
        tmr = new System.Windows.Forms.Timer { Interval = 16 }; tmr.Tick += OnTick; tmr.Start();
        new Thread(Scan) { IsBackground = true }.Start();
        FormClosing += delegate(object s, FormClosingEventArgs e) { if (worker != null && worker.IsAlive) { e.Cancel = true; AskCancel(); } };
        SizeChanged += delegate { ApplyShape(); };
        ApplyShape();
    }

    TextBox MakeBox(string text)
    {
        var b = new TextBox { BorderStyle = BorderStyle.None, BackColor = Color.FromArgb(36, 35, 64), ForeColor = Ink, Text = text, Visible = false, Font = new Font("Segoe UI", 11.5f * sc, FontStyle.Regular, GraphicsUnit.Pixel) };
        Controls.Add(b); return b;
    }

    void ApplyShape()
    {
        using (var p = Round(new RectangleF(0, 0, ClientSize.Width, ClientSize.Height), 18 * sc)) Region = new Region(p);
    }

    Dot NewDot(bool anywhere)
    {
        return new Dot { X = (float)rnd.NextDouble() * W, Y = anywhere ? (float)rnd.NextDouble() * H : H + 5, VX = (float)(rnd.NextDouble() - .5) * .25f, VY = -(float)(.05 + rnd.NextDouble() * .25),
            S = (float)(1 + rnd.NextDouble() * 2.2), Ph = (float)(rnd.NextDouble() * 6.28) };
    }

    // ================================================================ package scan + drives
    void Scan()
    {
        try
        {
            using (var fs = Open()) using (var zip = new ZipArchive(fs, ZipArchiveMode.Read))
                foreach (var e in zip.Entries) { if (e.FullName.EndsWith("/")) continue; phaseTotal[Classify(e.FullName)] += e.Length; scanFiles++; }
        }
        catch { for (int i = 0; i < NP; i++) phaseTotal[i] = Info.TotalBytes / NP; }
        scanned = true;
    }

    long Total() { long s = 0; for (int i = 0; i < NP; i++) s += phaseTotal[i]; return s > 0 ? s : Info.TotalBytes; }

    void RefreshDrives()
    {
        drives.Clear();
        try
        {
            foreach (var d in DriveInfo.GetDrives())
                if (d.DriveType == DriveType.Fixed && d.IsReady && drives.Count < 4)
                    drives.Add(new DriveTile { Root = d.RootDirectory.FullName, Label = d.Name.Substring(0, 2), Free = d.AvailableFreeSpace, Total = d.TotalSize });
        }
        catch { }
    }

    static string PayloadPath() { string pak = Path.ChangeExtension(Application.ExecutablePath, ".pak"); return File.Exists(pak) ? pak : Application.ExecutablePath; }
    static FileStream Open() { return new FileStream(PayloadPath(), FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 20); }

    // ================================================================ helpers
    static string Fmt(long b) { return b >= 1L << 30 ? (b / (double)(1L << 30)).ToString("0.0") + " GB" : (b / (double)(1L << 20)).ToString("0") + " MB"; }
    static string Dur(double s) { int x = (int)Math.Max(0, s); return x >= 3600 ? (x / 3600) + "h " + (x % 3600 / 60) + "m" : x >= 60 ? (x / 60) + "m " + (x % 60).ToString("00") + "s" : x + "s"; }
    static double Ease(double x) { x = Math.Max(0, Math.Min(1, x)); return 1 - Math.Pow(1 - x, 3); }
    static Color Lerp(Color a, Color b, double f) { f = Math.Max(0, Math.Min(1, f)); return Color.FromArgb((int)(a.A + (b.A - a.A) * f), (int)(a.R + (b.R - a.R) * f), (int)(a.G + (b.G - a.G) * f), (int)(a.B + (b.B - a.B) * f)); }
    double ga = 1; // global alpha for page transitions
    Color A(Color c, int a) { return Color.FromArgb((int)(Math.Max(0, Math.Min(255, a)) * ga), c); }
    Color A(Color c) { return A(c, c.A); }

    static GraphicsPath Round(RectangleF r, float rad)
    {
        var p = new GraphicsPath(); float d = Math.Min(rad * 2, Math.Min(r.Width, r.Height));
        if (d <= 0) { p.AddRectangle(r); return p; }
        p.AddArc(r.X, r.Y, d, d, 180, 90); p.AddArc(r.Right - d, r.Y, d, d, 270, 90); p.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90); p.AddArc(r.X, r.Bottom - d, d, d, 90, 90); p.CloseFigure(); return p;
    }

    void Txt(Graphics g, string s, Font f, Color c, float x, float y, float w = 0, StringAlignment al = StringAlignment.Near, float h = 0)
    {
        using (var br = new SolidBrush(A(c))) using (var sf = new StringFormat { Alignment = al, LineAlignment = h > 0 ? StringAlignment.Center : StringAlignment.Near, Trimming = StringTrimming.EllipsisCharacter })
            g.DrawString(s, f, br, w > 0 ? new RectangleF(x, y, w, h > 0 ? h : 2000) : new RectangleF(x, y, 2000, h > 0 ? h : 2000), sf);
    }

    void Panel(Graphics g, RectangleF r, int alpha = 22, float rad = 14, Color? border = null)
    {
        using (var p = Round(r, rad))
        {
            using (var br = new SolidBrush(A(Color.White, alpha))) g.FillPath(br, p);
            using (var pen = new Pen(border.HasValue ? A(border.Value) : A(Color.White, 26), 1f)) g.DrawPath(pen, p);
        }
    }

    bool Over(Rectangle r) { return r.Contains(mouse); }

    // returns true if hovered
    bool Button(Graphics g, string id, Rectangle r, string text, bool primary, bool enabled = true)
    {
        bool hv = enabled && Over(r); bool down = hv && MouseButtons == MouseButtons.Left;
        if (enabled) nextHits.Add(new Hit { R = r, Id = id });
        var rr = new RectangleF(r.X, r.Y + (down ? 1 : 0), r.Width, r.Height);
        using (var p = Round(rr, r.Height / 2f))
        {
            if (primary)
            {
                if (hv) using (var glow = new SolidBrush(A(Acc, 40))) { var gr = rr; gr.Inflate(6, 6); using (var gp = Round(gr, r.Height / 2f + 6)) g.FillPath(glow, gp); }
                using (var br = new LinearGradientBrush(rr, A(enabled ? (hv ? Color.FromArgb(150, 120, 255) : Acc) : Faint), A(enabled ? (hv ? Color.FromArgb(40, 224, 255) : Color.FromArgb(0, 170, 255)) : Faint), 0f)) g.FillPath(br, p);
            }
            else
            {
                using (var br = new SolidBrush(A(Color.White, hv ? 34 : 14))) g.FillPath(br, p);
                using (var pen = new Pen(A(Color.White, hv ? 90 : 46))) g.DrawPath(pen, p);
            }
        }
        Txt(g, text, fH2, enabled ? Color.White : Dim, rr.X, rr.Y, rr.Width, StringAlignment.Center, rr.Height);
        return hv;
    }

    void Toggle(Graphics g, string id, Rectangle r, string label, bool on, string sub = null)
    {
        nextHits.Add(new Hit { R = new Rectangle(r.X, r.Y, r.Width, r.Height), Id = id });
        var tr = new RectangleF(r.X, r.Y + (r.Height - 22) / 2f, 40, 22);
        using (var p = Round(tr, 11))
        {
            using (var br = new SolidBrush(on ? A(Acc) : A(Color.White, 40))) g.FillPath(br, p);
        }
        float kx = tr.X + 3 + (on ? 18 : 0);
        using (var br = new SolidBrush(A(Color.White))) g.FillEllipse(br, kx, tr.Y + 3, 16, 16);
        Txt(g, label, fBody, Ink, r.X + 52, r.Y, r.Width - 52, StringAlignment.Near, sub == null ? r.Height : 22);
        if (sub != null) Txt(g, sub, fSmall, Dim, r.X + 52, r.Y + 20, r.Width - 52);
    }

    // ================================================================ timing / input
    void OnTick(object s, EventArgs e)
    {
        t += 0.016; if (pageT < 1) pageT = Math.Min(1, pageT + 0.045);
        foreach (var d in dots) { d.X += d.VX; d.Y += d.VY; if (d.Y < -6) { d.Y = H + 5; d.X = (float)rnd.NextDouble() * W; } if (d.X < -6) d.X = W + 5; if (d.X > W + 6) d.X = -5; }
        for (int i = confetti.Count - 1; i >= 0; i--) { var c = confetti[i]; c.X += c.VX; c.Y += c.VY; c.VY += .12f; c.VX *= .995f; c.Rot += c.VR; if (c.Y > H + 20) confetti.RemoveAt(i); }
        if (page == 3)
        {
            double target = Total() > 0 ? Math.Min(1.0, done / (double)Total()) : 0;
            shownFrac += (target - shownFrac) * 0.12;
            if (finished && !failed && !cancel && shownFrac > .985) GoTo(4);
            if ((finished && (failed || cancel)) ) GoTo(4);
        }
        if (page == 4) doneAnim = Math.Min(1, doneAnim + 0.02);
        Invalidate();
    }

    void GoTo(int p)
    {
        if (p == 1 || p == 2) { }
        page = p; pageT = 0; txtDir.Visible = txtLib.Visible = false;
        if (p == 4 && !failed && !cancel) { for (int i = 0; i < 140; i++) Burst(); }
    }

    void Burst()
    {
        Color[] cs = { Acc, Acc2, Good, Warn, Color.FromArgb(244, 114, 182) };
        double a = rnd.NextDouble() * Math.PI * 2, v = 2 + rnd.NextDouble() * 7;
        confetti.Add(new Conf { X = RAIL + (W - RAIL) / 2f, Y = 250, VX = (float)(Math.Cos(a) * v), VY = (float)(Math.Sin(a) * v - 4), Rot = (float)(rnd.NextDouble() * 6), VR = (float)(rnd.NextDouble() - .5) * .4f, S = 4 + (float)rnd.NextDouble() * 5, C = cs[rnd.Next(cs.Length)] });
    }

    Point Logical(Point p) { return new Point((int)(p.X / sc), (int)(p.Y / sc)); }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        mouse = Logical(e.Location); string h = ""; bool hand = false;
        foreach (var x in hits) if (x.R.Contains(mouse)) { h = x.Id; hand = true; }
        hover = h; Cursor = hand ? Cursors.Hand : Cursors.Default; base.OnMouseMove(e);
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        base.OnMouseDown(e); if (e.Button != MouseButtons.Left) return;
        var p = Logical(e.Location);
        for (int i = hits.Count - 1; i >= 0; i--) if (hits[i].R.Contains(p)) { DoClick(hits[i].Id); return; }
        if (p.Y < 46) { ReleaseCapture(); SendMessage(Handle, 0xA1, 2, 0); }       // drag the window by its top strip
    }

    void AskCancel()
    {
        if (MessageBox.Show(this, "Stop installing? Everything unpacked so far will be removed.", AppName, MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes) cancel = true;
    }

    void DoClick(string id)
    {
        switch (id)
        {
            case "close": if (worker != null && worker.IsAlive) AskCancel(); else Close(); break;
            case "min": WindowState = FormWindowState.Minimized; break;
            case "start": GoTo(1); break;
            case "back": GoTo(page - 1); break;
            case "next": if (page == 1 && !ValidPath()) break; GoTo(page + 1); break;
            case "browse": Browse(txtDir, "Choose where Character Art Studio is installed"); break;
            case "browselib": Browse(txtLib, "Choose where your library (images, projects, exports) is kept"); break;
            case "customlib": customLib = !customLib; break;
            case "desktop": optDesktop = !optDesktop; break;
            case "menu": optMenu = !optMenu; break;
            case "launchopt": optLaunch = !optLaunch; break;
            case "log": showLog = !showLog; break;
            case "install": BeginInstall(); break;
            case "cancel": AskCancel(); break;
            case "finish": if (optLaunch && !failed && !cancel && File.Exists(Path.Combine(installDir, MainExe))) Launch(installDir); Close(); break;
            case "retry": failed = false; cancel = false; finished = false; GoTo(1); break;
            default:
                if (id.StartsWith("drive:")) { var d = drives[int.Parse(id.Substring(6))]; txtDir.Text = Path.Combine(d.Root, "CharacterArtStudio"); }
                break;
        }
    }

    void Browse(TextBox box, string desc)
    {
        using (var d = new FolderBrowserDialog { Description = desc, ShowNewFolderButton = true })
        {
            try { if (Directory.Exists(box.Text)) d.SelectedPath = box.Text; } catch { }
            if (d.ShowDialog(this) == DialogResult.OK)
            {
                string sel = d.SelectedPath;
                bool occupied = Directory.Exists(sel) && Directory.GetFileSystemEntries(sel).Length > 0 && !File.Exists(Path.Combine(sel, MainExe));
                box.Text = occupied ? Path.Combine(sel, box == txtDir ? "CharacterArtStudio" : "CharacterArtStudio Library") : sel;
            }
        }
    }

    // ---- path validation (returns message + level)
    string PathMsg(out int level)
    {
        level = 0; string p = (installDir ?? "").Trim();
        if (p.Length < 3) { level = 2; return "Enter a folder path."; }
        try { p = Path.GetFullPath(p); } catch { level = 2; return "That is not a valid folder path."; }
        if (!Path.IsPathRooted(p)) { level = 2; return "Use a full path such as D:\\Studio."; }
        string root = Path.GetPathRoot(p); long free;
        try { free = new DriveInfo(root).AvailableFreeSpace; } catch { level = 2; return "That drive isn't available."; }
        long need = Total() + (512L << 20);
        if (free < need) { level = 2; return "Not enough room on " + root + " - need " + Fmt(need) + ", only " + Fmt(free) + " free."; }
        if (p.StartsWith(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), StringComparison.OrdinalIgnoreCase)) { level = 1; return "Program Files needs administrator rights; the studio also writes your library here. A folder under your user profile or another drive is better."; }
        if (Directory.Exists(p) && Directory.GetFileSystemEntries(p).Length > 0 && !File.Exists(Path.Combine(p, ".installed")) && !File.Exists(Path.Combine(p, MainExe))) { level = 1; return "This folder already has files in it. They won't be touched, but a fresh folder is tidier."; }
        if (File.Exists(Path.Combine(p, ".installed"))) { level = 1; return "An existing installation was found here and will be updated. Your library is kept."; }
        return "Looks good - " + Fmt(free - need > 0 ? free - Total() : 0) + " will remain free on " + root;
    }

    bool ValidPath() { int lv; PathMsg(out lv); if (customLib) { try { Path.GetFullPath(libDir); } catch { return false; } } return lv < 2 && scanned; }

    // ================================================================ painting
    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics; g.SmoothingMode = SmoothingMode.AntiAlias; g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit; g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.ScaleTransform(sc, sc); nextHits = new List<Hit>();
        ga = 1; PaintBackground(g); PaintRail(g);
        // page content fades and slides in
        double ep = Ease(pageT); ga = ep; var st = g.Save(); g.TranslateTransform((float)((1 - ep) * 28), 0);
        txtDir.Visible = page == 1; txtLib.Visible = page == 1 && customLib;
        try { switch (page) { case 0: PaintWelcome(g); break; case 1: PaintLocation(g); break; case 2: PaintReview(g); break; case 3: PaintInstall(g); break; default: PaintDone(g); break; } }
        catch (Exception ex) { try { File.AppendAllText(Path.Combine(Path.GetTempPath(), "cas_setup_paint.log"), ex.ToString() + Environment.NewLine); } catch { } }
        g.Restore(st); ga = 1;
        PaintChrome(g);
        hits = nextHits;
    }

    void PaintBackground(Graphics g)
    {
        using (var br = new LinearGradientBrush(new Rectangle(0, 0, W, H), Color.FromArgb(10, 11, 26), Color.FromArgb(26, 16, 54), 55f)) g.FillRectangle(br, 0, 0, W, H);
        // drifting aurora orbs
        for (int i = 0; i < 3; i++)
        {
            float cx = (float)(W * (0.25 + 0.5 * i / 2.0) + Math.Sin(t * .35 + i * 2.1) * 120), cy = (float)(H * (0.3 + 0.35 * (i % 2)) + Math.Cos(t * .27 + i) * 80), r = 300 + i * 40;
            Color c = i == 0 ? Acc : i == 1 ? Acc2 : Color.FromArgb(236, 72, 153);
            using (var path = new GraphicsPath())
            {
                path.AddEllipse(cx - r, cy - r, r * 2, r * 2);
                using (var pb = new PathGradientBrush(path) { CenterColor = Color.FromArgb(i == 1 ? 30 : 46, c), SurroundColors = new[] { Color.FromArgb(0, c) } }) g.FillPath(pb, path);
            }
        }
        // constellation
        for (int i = 0; i < dots.Count; i++)
        {
            var a = dots[i];
            for (int j = i + 1; j < dots.Count; j++)
            {
                var b = dots[j]; float dx = a.X - b.X, dy = a.Y - b.Y, d2 = dx * dx + dy * dy;
                if (d2 < 9000) using (var pen = new Pen(Color.FromArgb((int)(34 * (1 - d2 / 9000f)), 160, 170, 255), 1f)) g.DrawLine(pen, a.X, a.Y, b.X, b.Y);
            }
            int al = (int)(90 + 70 * Math.Sin(t * 1.5 + a.Ph));
            using (var br = new SolidBrush(Color.FromArgb(Math.Max(20, al), 190, 200, 255))) g.FillEllipse(br, a.X - a.S / 2, a.Y - a.S / 2, a.S, a.S);
        }
        foreach (var c in confetti) { var st = g.Save(); g.TranslateTransform(c.X, c.Y); g.RotateTransform(c.Rot * 57f); using (var br = new SolidBrush(c.C)) g.FillRectangle(br, -c.S / 2, -c.S / 4, c.S, c.S / 2); g.Restore(st); }
    }

    void PaintRail(Graphics g)
    {
        using (var br = new SolidBrush(Color.FromArgb(120, 6, 7, 18))) g.FillRectangle(br, 0, 0, RAIL, H);
        using (var pen = new Pen(Color.FromArgb(24, 255, 255, 255))) g.DrawLine(pen, RAIL, 0, RAIL, H);
        // logo mark
        var lr = new RectangleF(28, 30, 44, 44);
        using (var p = Round(lr, 12)) using (var br = new LinearGradientBrush(lr, Acc, Acc2, 45f)) g.FillPath(br, p);
        using (var br = new SolidBrush(Color.FromArgb(235, 255, 255, 255))) { g.FillEllipse(br, 41, 40, 18, 18); g.FillPie(br, 36, 56, 28, 24, 180, 180); }
        float pulse = (float)(1 + .12 * Math.Sin(t * 3));
        using (var br = new SolidBrush(Color.FromArgb(255, 255, 214, 90))) { var cx = 66f; var cy = 36f; g.FillEllipse(br, cx - 4 * pulse, cy - 4 * pulse, 8 * pulse, 8 * pulse); }
        Txt(g, "Character", fH1, Ink, 28, 86); Txt(g, "Art Studio", fH1, Ink, 28, 112);
        Txt(g, "Setup  -  v" + Info.Version, fSmall, Dim, 29, 146);
        // stepper
        string[] steps = { "Welcome", "Location", "Review", "Install", "Finish" };
        int y0 = 220;
        using (var pen = new Pen(Color.FromArgb(34, 255, 255, 255), 2f)) g.DrawLine(pen, 49, y0 + 14, 49, y0 + 14 + 4 * 52);
        float fill = Math.Min(4, page + (page == 3 ? (float)shownFrac * 0.0f : 0));
        using (var pen = new Pen(Acc, 2f)) g.DrawLine(pen, 49, y0 + 14, 49, y0 + 14 + fill * 52);
        for (int i = 0; i < 5; i++)
        {
            float y = y0 + i * 52; bool cur = i == page, past = i < page;
            if (cur) { using (var br = new SolidBrush(Color.FromArgb((int)(50 + 30 * Math.Sin(t * 4)), Acc))) g.FillEllipse(br, 49 - 17, y + 14 - 17, 34, 34); }
            using (var br = new SolidBrush(past ? Good : cur ? Acc : Color.FromArgb(70, 80, 120))) g.FillEllipse(br, 49 - 11, y + 3, 22, 22);
            if (past) using (var pen = new Pen(Color.FromArgb(12, 13, 28), 2.2f)) { g.DrawLine(pen, 44, y + 14, 48, y + 18); g.DrawLine(pen, 48, y + 18, 55, y + 10); }
            else Txt(g, (i + 1).ToString(), fSmall, Color.White, 38, y + 3, 22, StringAlignment.Center, 22);
            Txt(g, steps[i], fBody, cur ? Ink : past ? Dim : Faint, 78, y + 3, 150, StringAlignment.Near, 22);
        }
        Txt(g, "Everything is included.\nNo downloads, no accounts.", fSmall, Faint, 28, H - 66);
    }

    void PaintChrome(Graphics g)
    {
        // window buttons
        var rx = new Rectangle(W - 44, 10, 30, 28); var rm = new Rectangle(W - 78, 10, 30, 28);
        nextHits.Add(new Hit { R = rx, Id = "close" }); nextHits.Add(new Hit { R = rm, Id = "min" });
        if (Over(rx)) using (var p = Round(rx, 8)) using (var br = new SolidBrush(Color.FromArgb(200, 220, 60, 70))) g.FillPath(br, p);
        if (Over(rm)) using (var p = Round(rm, 8)) using (var br = new SolidBrush(Color.FromArgb(40, 255, 255, 255))) g.FillPath(br, p);
        using (var pen = new Pen(Color.FromArgb(200, 255, 255, 255), 1.6f))
        { g.DrawLine(pen, rx.X + 10, rx.Y + 9, rx.X + 20, rx.Y + 19); g.DrawLine(pen, rx.X + 20, rx.Y + 9, rx.X + 10, rx.Y + 19); g.DrawLine(pen, rm.X + 10, rm.Y + 14, rm.X + 20, rm.Y + 14); }
    }

    // ---------------------------------------------------------------- page 0: welcome
    void PaintWelcome(Graphics g)
    {
        int x = RAIL + 48;
        Txt(g, "Welcome", fTitle, Ink, x, 62);
        Txt(g, "A private, GPU-powered art studio for characters,\nstoryboards and game assets. Everything runs on this PC.", fBody, Dim, x, 122);
        string[] ti = { "Image engine", "Animation", "Cutouts and sprites", "Fully offline" };
        string[] ts = { "DreamShaper 8 + Hyper-SD paints a picture in about 0.4 s.", "AnimateDiff-Lightning brings your keyframes to life.", "ISNet removes backgrounds for stickers, icons and sprites.", "Models are bundled. No downloads or accounts, ever." };
        for (int i = 0; i < 4; i++)
        {
            var r = new RectangleF(x + (i % 2) * 308, 200 + (i / 2) * 118, 292, 102);
            bool hv = Over(Rectangle.Round(r)); Panel(g, r, hv ? 34 : 20, 16, hv ? PCol[i + (i > 2 ? 0 : 0)] : (Color?)null);
            var ic = new RectangleF(r.X + 16, r.Y + 16, 38, 38);
            using (var p = Round(ic, 11)) using (var br = new LinearGradientBrush(ic, A(PCol[(i + 2) % NP]), A(PCol[(i + 3) % NP]), 45f)) g.FillPath(br, p);
            DrawGlyph(g, i, ic);
            Txt(g, ti[i], fH2, Ink, r.X + 68, r.Y + 16); Txt(g, ts[i], fSmall, Dim, r.X + 68, r.Y + 40, 210);
        }
        Txt(g, "Installation takes about two minutes and needs " + Fmt(Total()) + " of disk space.", fBody, Dim, x, 450);
        Button(g, "start", new Rectangle(x, 490, 190, 46), "Get started", true);
    }

    void DrawGlyph(Graphics g, int i, RectangleF r)
    {
        using (var pen = new Pen(A(Color.White), 2.2f)) using (var br = new SolidBrush(A(Color.White)))
        {
            float cx = r.X + r.Width / 2, cy = r.Y + r.Height / 2;
            if (i == 0) { g.DrawRectangle(pen, cx - 9, cy - 8, 18, 16); g.FillEllipse(br, cx + 2, cy - 5, 4, 4); g.DrawLine(pen, cx - 9, cy + 8, cx - 2, cy + 1); g.DrawLine(pen, cx - 2, cy + 1, cx + 3, cy + 6); }
            else if (i == 1) { g.FillPolygon(br, new[] { new PointF(cx - 5, cy - 8), new PointF(cx - 5, cy + 8), new PointF(cx + 9, cy) }); }
            else if (i == 2) { g.DrawEllipse(pen, cx - 8, cy - 8, 16, 16); using (var dp = new Pen(A(Color.White), 2.2f) { DashStyle = DashStyle.Dot }) g.DrawEllipse(dp, cx - 12, cy - 12, 24, 24); }
            else { g.DrawEllipse(pen, cx - 8, cy - 4, 16, 12); g.DrawArc(pen, cx - 5, cy - 11, 10, 14, 180, 180); }
        }
    }

    // ---------------------------------------------------------------- page 1: location
    void PaintLocation(Graphics g)
    {
        int x = RAIL + 44, w = W - RAIL - 88;
        Txt(g, "Choose where to install", fH1, Ink, x, 52);
        Txt(g, "The studio and its models need " + Fmt(Total()) + ". Models load from disk every time you generate, so a fast drive (SSD) makes the studio feel snappier.", fSmall, Dim, x, 88, w);
        // drive tiles
        int tx = x;
        for (int i = 0; i < drives.Count; i++)
        {
            var d = drives[i]; bool fit = d.Free >= Total() + (512L << 20);
            string sel = "";
            try { sel = Path.GetPathRoot(Path.GetFullPath(installDir ?? "")); } catch { }
            bool on = string.Equals(sel, d.Root, StringComparison.OrdinalIgnoreCase);
            var r = new Rectangle(tx, 132, 148, 84); tx += 158;
            nextHits.Add(new Hit { R = r, Id = "drive:" + i });
            bool hv = Over(r);
            Panel(g, r, on ? 40 : hv ? 30 : 16, 14, on ? Acc : (Color?)null);
            Txt(g, d.Label, fH1, fit ? Ink : Dim, r.X + 14, r.Y + 8);
            Txt(g, Fmt(d.Free) + " free", fSmall, fit ? Dim : Bad, r.X + 14, r.Y + 40);
            var bar = new RectangleF(r.X + 14, r.Y + 62, r.Width - 28, 6);
            using (var p = Round(bar, 3)) using (var br = new SolidBrush(A(Color.White, 30))) g.FillPath(br, p);
            float used = 1f - (float)d.Free / d.Total; var ub = new RectangleF(bar.X, bar.Y, bar.Width * used, 6);
            using (var p = Round(ub, 3)) using (var br = new SolidBrush(A(fit ? Acc2 : Bad))) g.FillPath(br, p);
            if (on) { using (var br = new SolidBrush(A(Acc))) g.FillEllipse(br, r.Right - 26, r.Y + 10, 16, 16); using (var pen = new Pen(A(Color.White), 2f)) { g.DrawLine(pen, r.Right - 22, r.Y + 18, r.Right - 19, r.Y + 21); g.DrawLine(pen, r.Right - 19, r.Y + 21, r.Right - 14, r.Y + 15); } }
        }
        // path field
        Txt(g, "INSTALL FOLDER", fSmall, Faint, x, 236);
        var fr = new RectangleF(x, 258, w - 120, 42); Panel(g, fr, 22, 12, txtDir.Focused ? Acc : (Color?)null);
        PlaceBox(txtDir, x + 14, 258, w - 140, 42);
        Button(g, "browse", new Rectangle(x + w - 108, 258, 108, 42), "Browse...", false);
        int lv; string msg = PathMsg(out lv);
        Color mc = lv == 0 ? Good : lv == 1 ? Warn : Bad;
        using (var br = new SolidBrush(A(mc))) g.FillEllipse(br, x + 2, 316, 10, 10);
        Txt(g, scanned ? msg : "Reading the package...", fSmall, mc, x + 20, 311, w - 20);
        // library
        Toggle(g, "customlib", new Rectangle(x, 360, w, 44), "Keep my library on a different drive", customLib, "Images, voices, projects, exports. Survives uninstalling.");
        if (customLib)
        {
            var lr = new RectangleF(x, 418, w - 120, 42); Panel(g, lr, 22, 12, txtLib.Focused ? Acc : (Color?)null);
            PlaceBox(txtLib, x + 14, 418, w - 140, 42);
            Button(g, "browselib", new Rectangle(x + w - 108, 418, 108, 42), "Browse...", false);
        }
        else Txt(g, "Library: " + Path.Combine(installDir ?? "", "library"), fSmall, Faint, x + 52, 414, w - 52);
        Button(g, "back", new Rectangle(x, 520, 110, 42), "Back", false);
        Button(g, "next", new Rectangle(x + w - 150, 520, 150, 42), "Continue", true, ValidPath());
    }

    void PlaceBox(TextBox b, int x, int y, int w, int h)
    {
        var f = b.Font; int th = (int)Math.Ceiling(f.GetHeight());
        b.SetBounds((int)(x * sc), (int)((y + (h - th / sc) / 2) * sc), (int)(w * sc), (int)(th));
    }

    // ---------------------------------------------------------------- page 2: review
    void PaintReview(Graphics g)
    {
        int x = RAIL + 44, w = W - RAIL - 88;
        Txt(g, "Ready to install", fH1, Ink, x, 52);
        Txt(g, "Here is what goes onto your PC and why. Nothing else is downloaded or changed.", fSmall, Dim, x, 88, w);
        for (int i = 0; i < NP; i++)
        {
            var r = new RectangleF(x, 114 + i * 50, w, 45); Panel(g, r, 16, 12);
            using (var br = new SolidBrush(A(PCol[i]))) g.FillEllipse(br, r.X + 16, r.Y + 15, 14, 14);
            Txt(g, PName[i], fH2, Ink, r.X + 42, r.Y + 3); Txt(g, PShort[i], fSmall, Dim, r.X + 42, r.Y + 24, w - 170);
            Txt(g, Fmt(phaseTotal[i]), fH2, PCol[i], r.Right - 100, r.Y, 86, StringAlignment.Far, r.Height);
        }
        int y = 428;
        Txt(g, "Folder", fSmall, Faint, x, y); Txt(g, installDir, fSmall, Ink, x + 70, y, w - 70);
        Txt(g, "Library", fSmall, Faint, x, y + 20); Txt(g, customLib ? libDir : Path.Combine(installDir, "library") + "  (default)", fSmall, Ink, x + 70, y + 20, w - 70);
        Toggle(g, "desktop", new Rectangle(x, 474, 200, 30), "Desktop shortcut", optDesktop);
        Toggle(g, "menu", new Rectangle(x + 200, 474, 200, 30), "Start menu entry", optMenu);
        Toggle(g, "launchopt", new Rectangle(x + 400, 474, 260, 30), "Launch when finished", optLaunch);
        Button(g, "back", new Rectangle(x, 522, 110, 42), "Back", false);
        Button(g, "install", new Rectangle(x + w - 190, 518, 190, 46), "Install", true);
    }

    // ---------------------------------------------------------------- page 3: install
    void PaintInstall(Graphics g)
    {
        int x = RAIL + 44, w = W - RAIL - 88;
        int ph = curPhase; if (ph < 0) ph = 0; if (ph >= NP) ph = NP - 1;
        Txt(g, finishStep != "" ? "Finishing up" : "Installing " + PName[ph].ToLower(), fH1, Ink, x, 40);
        Txt(g, finishStep != "" ? finishStep : PWhy[ph], fSmall, Dim, x, 76, w);
        // ring
        float cx = x + 112, cy = 206, rad = 74;
        PaintRing(g, cx, cy, rad, shownFrac, ph);
        Txt(g, ((int)(shownFrac * 100)).ToString() + "%", fBig, Ink, cx - 90, cy - 40, 180, StringAlignment.Center);
        Txt(g, Fmt(done) + " of " + Fmt(Total()), fSmall, Dim, cx - 90, cy + 18, 180, StringAlignment.Center);
        // stats
        double el = clock.Elapsed.TotalSeconds; double eta = speed > 1e6 ? (Total() - done) / speed : 0;
        float sx = x + 244; int sw = (w - 244 - 20) / 3;
        StatCard(g, sx, 150, sw, "SPEED", (speed / 1048576.0).ToString("0") + " MB/s");
        StatCard(g, sx + sw + 10, 150, sw, "ELAPSED", Dur(el));
        StatCard(g, sx + (sw + 10) * 2, 150, sw, "TIME LEFT", eta > 0 ? Dur(eta) : "...");
        // shimmer bar
        var br0 = new RectangleF(sx, 226, w - 244, 12);
        using (var p = Round(br0, 6)) using (var b = new SolidBrush(A(Color.White, 24))) g.FillPath(b, p);
        var fillr = new RectangleF(br0.X, br0.Y, (float)(br0.Width * shownFrac), br0.Height);
        if (fillr.Width > 2)
        {
            using (var p = Round(fillr, 6)) using (var b = new LinearGradientBrush(fillr, A(Acc), A(Acc2), 0f)) g.FillPath(b, p);
            var st = g.Save(); using (var p = Round(fillr, 6)) g.SetClip(p, CombineMode.Intersect);
            float sh = (float)((t * 260) % (fillr.Width + 120)) - 60;
            {
                var lb = new LinearGradientBrush(new PointF(fillr.X + sh - 40, 0), new PointF(fillr.X + sh + 40, 0), Color.FromArgb(0, 255, 255, 255), Color.FromArgb(110, 255, 255, 255)); g.FillRectangle(lb, fillr.X + sh - 40, fillr.Y, 80, fillr.Height); lb.Dispose(); }
            g.Restore(st);
        }
        Txt(g, finishStep != "" ? finishStep : (curFile ?? ""), fMono, Faint, sx, 246, w - 244);
        // phase checklist
        int py = 294;
        for (int i = 0; i < NP; i++)
        {
            var r = new RectangleF(x, py + i * 31, w, 28);
            bool isDone = phaseTotal[i] > 0 && phaseDone[i] >= phaseTotal[i] || (finishStep != ""), active = i == curPhase && !isDone;
            if (active) Panel(g, r, 22, 10, PCol[i]);
            float ix = r.X + 14, iy = r.Y + 14;
            if (isDone) { using (var b = new SolidBrush(A(Good))) g.FillEllipse(b, ix - 9, iy - 9, 18, 18); using (var pen = new Pen(A(Color.FromArgb(12, 13, 28)), 2f)) { g.DrawLine(pen, ix - 4, iy, ix - 1, iy + 3); g.DrawLine(pen, ix - 1, iy + 3, ix + 4, iy - 3); } }
            else if (active) { using (var pen = new Pen(A(PCol[i]), 2.4f)) g.DrawArc(pen, ix - 8, iy - 8, 16, 16, (float)(t * 360) % 360, 250); }
            else using (var pen = new Pen(A(Color.White, 50), 1.6f)) g.DrawEllipse(pen, ix - 7, iy - 7, 14, 14);
            Txt(g, PName[i], fBody, isDone || active ? Ink : Faint, r.X + 38, r.Y, 170, StringAlignment.Near, r.Height);
            Txt(g, PSub[i], fSmall, active ? Dim : Faint, r.X + 200, r.Y, 230, StringAlignment.Near, r.Height);
            float frac = phaseTotal[i] > 0 ? Math.Min(1f, phaseDone[i] / (float)phaseTotal[i]) : 0;
            var mb = new RectangleF(r.Right - 190, r.Y + 11, 100, 5);
            using (var p = Round(mb, 2.5f)) using (var b = new SolidBrush(A(Color.White, 26))) g.FillPath(b, p);
            if (frac > 0) using (var p = Round(new RectangleF(mb.X, mb.Y, mb.Width * frac, 5), 2.5f)) using (var b = new SolidBrush(A(PCol[i]))) g.FillPath(b, p);
            Txt(g, Fmt(phaseTotal[i]), fSmall, active ? Ink : Faint, r.Right - 82, r.Y, 74, StringAlignment.Far, r.Height);
        }
        // details log
        Rectangle lt = new Rectangle(x, 496, 110, 24); nextHits.Add(new Hit { R = lt, Id = "log" });
        Txt(g, (showLog ? "Hide details" : "Show details"), fSmall, Acc2, x, 498);
        if (showLog)
        {
            string[] ls; lock (lk) ls = log.ToArray();
            for (int i = 0; i < 3 && i < ls.Length; i++) Txt(g, ls[ls.Length - 1 - i], fMono, i == 0 ? Dim : Faint, x + 108, 498 + i * 17, w - 230);
        }
        Button(g, "cancel", new Rectangle(x + w - 110, 514, 110, 42), cancel ? "Stopping..." : "Cancel", false, !cancel && !finished);
    }

    void StatCard(Graphics g, float x, float y, int w, string label, string val)
    {
        Panel(g, new RectangleF(x, y, w, 62), 16, 12);
        Txt(g, label, fSmall, Faint, x + 14, y + 8); Txt(g, val, fH2, Ink, x + 14, y + 30, w - 20);
    }

    void PaintRing(Graphics g, float cx, float cy, float r, double frac, int ph)
    {
        // soft glow
        using (var path = new GraphicsPath())
        {
            path.AddEllipse(cx - r - 40, cy - r - 40, (r + 40) * 2, (r + 40) * 2);
            using (var pb = new PathGradientBrush(path) { CenterColor = A(PCol[ph], (int)(40 + 14 * Math.Sin(t * 3))), SurroundColors = new[] { Color.FromArgb(0, PCol[ph]) } }) g.FillPath(pb, path);
        }
        using (var pen = new Pen(A(Color.White, 22), 12f)) g.DrawEllipse(pen, cx - r, cy - r, r * 2, r * 2);
        // rotating dashed halo
        using (var pen = new Pen(A(Color.White, 40), 1.4f) { DashStyle = DashStyle.Dash })
        { var st = g.Save(); g.TranslateTransform(cx, cy); g.RotateTransform((float)(t * 18)); g.DrawEllipse(pen, -r - 16, -r - 16, (r + 16) * 2, (r + 16) * 2); g.Restore(st); }
        double sweep = 360 * frac; int segs = (int)(sweep / 3) + 1;
        for (int i = 0; i < segs; i++)
        {
            float a0 = -90 + i * 3f, len = (float)Math.Min(3.6, sweep - i * 3); if (len <= 0) break;
            using (var pen = new Pen(A(Lerp(Acc, Acc2, i / (double)Math.Max(1, 119))), 12f)) g.DrawArc(pen, cx - r, cy - r, r * 2, r * 2, a0, len + .6f);
        }
        double ang = (-90 + sweep) * Math.PI / 180; float hx = cx + (float)Math.Cos(ang) * r, hy = cy + (float)Math.Sin(ang) * r;
        if (frac > 0.003 && frac < 0.999)
        {
            using (var b = new SolidBrush(A(Color.White, 60))) g.FillEllipse(b, hx - 14, hy - 14, 28, 28);
            using (var b = new SolidBrush(A(Color.White))) g.FillEllipse(b, hx - 6.5f, hy - 6.5f, 13, 13);
        }
    }

    // ---------------------------------------------------------------- page 4: done
    void PaintDone(Graphics g)
    {
        int x = RAIL + 44, w = W - RAIL - 88; bool ok = !failed && !cancel;
        float cx = RAIL + (W - RAIL) / 2f, cy = 200;
        Color c = ok ? Good : failed ? Bad : Warn; double pu = 1 + .03 * Math.Sin(t * 3);
        using (var path = new GraphicsPath())
        {
            path.AddEllipse(cx - 120, cy - 120, 240, 240);
            using (var pb = new PathGradientBrush(path) { CenterColor = A(c, 60), SurroundColors = new[] { Color.FromArgb(0, c) } }) g.FillPath(pb, path);
        }
        float rr = (float)(62 * pu);
        using (var pen = new Pen(A(c), 7f)) g.DrawArc(pen, cx - rr, cy - rr, rr * 2, rr * 2, -90, (float)(360 * Ease(doneAnim * 1.6)));
        double k = Ease(Math.Max(0, doneAnim * 1.6 - .5));
        using (var pen = new Pen(A(c), 8f) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round })
        {
            if (ok)
            {
                PointF p0 = new PointF(cx - 26, cy + 2), p1 = new PointF(cx - 8, cy + 20), p2 = new PointF(cx + 28, cy - 18);
                if (k < .4) g.DrawLine(pen, p0, new PointF(p0.X + (p1.X - p0.X) * (float)(k / .4), p0.Y + (p1.Y - p0.Y) * (float)(k / .4)));
                else { g.DrawLine(pen, p0, p1); float f = (float)((k - .4) / .6); g.DrawLine(pen, p1, new PointF(p1.X + (p2.X - p1.X) * f, p1.Y + (p2.Y - p1.Y) * f)); }
            }
            else if (k > 0) { g.DrawLine(pen, cx - 20, cy - 20, cx + 20, cy + 20); g.DrawLine(pen, cx + 20, cy - 20, cx - 20, cy + 20); }
        }
        string title = ok ? "You're all set" : failed ? "Setup couldn't finish" : "Setup cancelled";
        Txt(g, title, fTitle, Ink, x, 290, w, StringAlignment.Center);
        string body = ok ? AppName + " is installed in\n" + installDir + "\n\nAn NVIDIA graphics card is used for generation. The first image after launch takes a few seconds while the model loads."
            : failed ? (error ?? "Unknown error") + "\n\nNothing was left behind. Check the free space on the drive and try again."
            : "Everything that was unpacked has been removed.";
        Txt(g, body, fBody, Dim, x, 350, w, StringAlignment.Center);
        if (ok) Toggle(g, "launchopt", new Rectangle((int)cx - 110, 462, 230, 30), "Launch the studio now", optLaunch);
        if (!ok) Button(g, "retry", new Rectangle((int)cx - 190, 500, 180, 46), "Try again", false);
        Button(g, "finish", new Rectangle((int)(ok ? cx - 90 : cx + 10), 508 - (ok ? 0 : 8), 180, 46), ok ? "Finish" : "Close", true);
    }

    // ================================================================ installing
    void BeginInstall()
    {
        try
        {
            installDir = Path.GetFullPath(installDir.Trim()); createdDir = !Directory.Exists(installDir); Directory.CreateDirectory(installDir);
            string probe = Path.Combine(installDir, ".write-test"); File.WriteAllText(probe, "x"); File.Delete(probe);
            if (customLib) { libDir = Path.GetFullPath(libDir.Trim()); Directory.CreateDirectory(libDir); }
        }
        catch (Exception ex) { MessageBox.Show(this, "Can't write to that folder:\n" + ex.Message, AppName, MessageBoxButtons.OK, MessageBoxIcon.Warning); GoTo(1); return; }
        failed = cancel = finished = false; done = 0; shownFrac = 0; curPhase = -1; doneAnim = 0; Array.Clear(phaseDone, 0, NP); finishStep = ""; log.Clear(); clock.Restart();
        GoTo(3); worker = new Thread(Extract) { IsBackground = true }; worker.Start();
    }

    class Item { public ZipArchiveEntry E; public int Ph; public int Ord; }

    void Extract()
    {
        long lastBytes = 0; long lastTick = Environment.TickCount; written = new List<string>();
        try
        {
            File.Delete(Path.Combine(installDir, ".installed"));
            using (var fs = Open()) using (var zip = new ZipArchive(fs, ZipArchiveMode.Read))
            {
                var items = new List<Item>(); int ord = 0;
                foreach (var e in zip.Entries) if (!e.FullName.EndsWith("/")) items.Add(new Item { E = e, Ph = Classify(e.FullName), Ord = ord++ });
                items.Sort(delegate(Item a, Item b) { return a.Ph != b.Ph ? a.Ph.CompareTo(b.Ph) : a.Ord.CompareTo(b.Ord); });
                long[] tot = new long[NP]; foreach (var it in items) tot[it.Ph] += it.E.Length; phaseTotal = tot; scanned = true;
                var buf = new byte[1 << 20];
                foreach (var it in items)
                {
                    if (cancel) break;
                    var e = it.E; curPhase = it.Ph; curFile = e.FullName;
                    string dest = Path.GetFullPath(Path.Combine(installDir, e.FullName.Replace('/', '\\')));
                    if (!dest.StartsWith(installDir, StringComparison.OrdinalIgnoreCase)) continue;
                    Directory.CreateDirectory(Path.GetDirectoryName(dest)); written.Add(dest);
                    using (var src = e.Open()) using (var dst = new FileStream(dest, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
                    {
                        int n;
                        while ((n = src.Read(buf, 0, buf.Length)) > 0)
                        {
                            dst.Write(buf, 0, n); done += n; phaseDone[it.Ph] += n;
                            long now = Environment.TickCount;
                            if (now - lastTick > 250) { double dt = (now - lastTick) / 1000.0, inst = (done - lastBytes) / dt; speed = speed == 0 ? inst : speed * .85 + inst * .15; lastTick = now; lastBytes = done; }
                            if (cancel) break;
                        }
                    }
                    if (e.Length > (4 << 20)) lock (lk) { log.Add((e.FullName.Length > 62 ? "..." + e.FullName.Substring(e.FullName.Length - 59) : e.FullName) + "   " + Fmt(e.Length)); if (log.Count > 40) log.RemoveAt(0); }
                    if (!cancel) { try { File.SetLastWriteTime(dest, e.LastWriteTime.DateTime); } catch { } }
                }
            }
            if (!cancel) { finishStep = "Writing settings and creating shortcuts"; curFile = ""; Finish(); }
        }
        catch (Exception ex) { error = ex.GetType().Name + ": " + ex.Message; failed = true; }

        if (cancel || failed)
        {
            if (createdDir) { try { Directory.Delete(installDir, true); } catch { } }
            else foreach (var f in written) { try { File.Delete(f); } catch { } }
        }
        done = Math.Max(done, cancel || failed ? done : Total());
        finished = true;
    }

    void Finish()
    {
        string exe = Path.Combine(installDir, MainExe), uninst = Path.Combine(installDir, "Uninstall.cmd");
        if (customLib) File.WriteAllText(Path.Combine(installDir, "library.path"), libDir, new System.Text.UTF8Encoding(false));
        else try { File.Delete(Path.Combine(installDir, "library.path")); } catch { }
        File.WriteAllText(uninst,
            "@echo off\r\nsetlocal\r\necho This removes Character Art Studio from \"%~dp0\".\r\nset KEEP=1\r\nif exist \"%~dp0library.path\" (echo Your library is stored in a separate folder and will not be touched.) else (choice /m \"Also delete your library (images, voices, projects)?\" /c YN /d N /t 15 & set KEEP=%errorlevel%)\r\n" +
            "taskkill /f /im CharacterArtStudio.exe >nul 2>&1\r\ndel \"%USERPROFILE%\\Desktop\\Character Art Studio.lnk\" >nul 2>&1\r\n" +
            "del \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\Character Art Studio.lnk\" >nul 2>&1\r\nreg delete \"HKCU\\" + RegKey + "\" /f >nul 2>&1\r\n" +
            "reg delete \"HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\CharacterArtStudio\" /f >nul 2>&1\r\n" +
            "if \"%KEEP%\"==\"2\" ( move \"%~dp0library\" \"%USERPROFILE%\\CharacterArtStudio-library-backup\" >nul 2>&1 )\r\n" +
            "set \"D=%~dp0\"\r\nset \"D=%D:~0,-1%\"\r\ncd /d \"%TEMP%\"\r\nstart \"\" /min cmd /c ping -n 3 127.0.0.1 ^>nul ^& rmdir /s /q \"%D%\"\r\nendlocal\r\n");
        File.WriteAllText(Path.Combine(installDir, ".installed"), Info.Stamp);
        using (var k = Registry.CurrentUser.CreateSubKey(RegKey)) { k.SetValue("InstallDir", installDir); k.SetValue("Stamp", Info.Stamp); k.SetValue("Version", Info.Version); }
        using (var k = Registry.CurrentUser.CreateSubKey(@"Software\Microsoft\Windows\CurrentVersion\Uninstall\CharacterArtStudio"))
        {
            k.SetValue("DisplayName", AppName); k.SetValue("DisplayVersion", Info.Version); k.SetValue("InstallLocation", installDir);
            k.SetValue("UninstallString", "\"" + uninst + "\""); k.SetValue("DisplayIcon", exe); k.SetValue("EstimatedSize", (int)(Total() / 1024), RegistryValueKind.DWord); k.SetValue("Publisher", AppName);
        }
        try { if (optDesktop) Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), AppName + ".lnk"), exe); } catch { }
        try { if (optMenu) Shortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), AppName + ".lnk"), exe); } catch { }
        Thread.Sleep(500);
    }

    static void Shortcut(string lnk, string target)
    {
        var tp = Type.GetTypeFromProgID("WScript.Shell"); object sh = Activator.CreateInstance(tp);
        object sc = tp.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, sh, new object[] { lnk }); Type st = sc.GetType();
        st.InvokeMember("TargetPath", BindingFlags.SetProperty, null, sc, new object[] { target });
        st.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, sc, new object[] { Path.GetDirectoryName(target) });
        st.InvokeMember("Description", BindingFlags.SetProperty, null, sc, new object[] { AppName });
        st.InvokeMember("Save", BindingFlags.InvokeMethod, null, sc, null);
    }

    public int RunSilent(string dir, string lib)
    {
        installDir = Path.GetFullPath(dir); createdDir = !Directory.Exists(installDir); Directory.CreateDirectory(installDir);
        if (lib != null) { customLib = true; libDir = lib; Directory.CreateDirectory(lib); }
        optDesktop = optMenu = false; Scan(); Extract();
        return !failed && !cancel ? 0 : 1;
    }

    public void Preview(int n, string dir)
    {
        if (dir != null) { installDir = dir; txtDir.Text = dir; }
        if (n == 3) BeginInstall(); else GoTo(n);
    }

    public static void Launch(string dir)
    {
        try { Process.Start(new ProcessStartInfo(Path.Combine(dir, MainExe)) { WorkingDirectory = dir, UseShellExecute = false, CreateNoWindow = true }); }
        catch (Exception ex) { MessageBox.Show("Could not start the studio:\n" + ex.Message, AppName); }
    }

    [STAThread]
    static void Main(string[] args)
    {
        try { SetProcessDPIAware(); } catch { }
        Application.EnableVisualStyles(); Application.SetCompatibleTextRenderingDefault(false);
        Info.Load();
        int si = Array.IndexOf(args, "--silent"), li = Array.IndexOf(args, "--library");
        if (si >= 0 && si + 1 < args.Length) { Environment.Exit(new Setup(null).RunSilent(args[si + 1], li >= 0 && li + 1 < args.Length ? args[li + 1] : null)); return; }
        int pv = Array.IndexOf(args, "--preview");
        if (pv >= 0 && pv + 1 < args.Length)
        {
            var f = new Setup(null); string pd = Array.IndexOf(args, "--dir") >= 0 ? args[Array.IndexOf(args, "--dir") + 1] : null;
            f.Shown += delegate { f.Preview(int.Parse(args[pv + 1]), pd); }; Application.Run(f); return;
        }
        string dir = null, stamp = null;
        try { using (var k = Registry.CurrentUser.OpenSubKey(RegKey)) if (k != null) { dir = k.GetValue("InstallDir") as string; stamp = k.GetValue("Stamp") as string; } } catch { }
        bool installed = dir != null && File.Exists(Path.Combine(dir, MainExe)) && File.Exists(Path.Combine(dir, ".installed"));
        bool force = Array.IndexOf(args, "--setup") >= 0;
        if (installed && stamp == Info.Stamp && !force) { Launch(dir); return; }
        if (installed && stamp != Info.Stamp && !force)
        {
            var r = MessageBox.Show("A different version of Character Art Studio is installed in:\n" + dir + "\n\nUpdate it to version " + Info.Version + "? (your library is kept)", AppName, MessageBoxButtons.YesNoCancel, MessageBoxIcon.Question);
            if (r == DialogResult.Cancel) return;
            if (r == DialogResult.No) { Launch(dir); return; }
        }
        int di = Array.IndexOf(args, "--dir");
        Application.Run(new Setup(installed ? dir : (di >= 0 && di + 1 < args.Length ? args[di + 1] : null)));
    }
}

