// SPDX-License-Identifier: MIT
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace VRAMLift {
    internal sealed class Engine {
        static readonly string[] Names = { "baseline", "candidate", "same_prefix", "answer" };
        internal static readonly string Home = AppDomain.CurrentDomain.BaseDirectory;
        internal readonly string DirectoryName;
        readonly Model model;
        readonly int[] prompt;
        readonly int length, workers, reserve, tier, threshold, primary, direct;
        readonly Action<string> progress;
        readonly CancellationToken cancellation;

        internal Engine(Model model, string question, int length, int workers, int reserve,
                        int tier, int threshold, int primary, int direct, Action<string> progress, CancellationToken token) {
            this.model = model;
            this.length = length;
            this.workers = workers;
            this.reserve = reserve;
            this.tier = tier;
            this.threshold = threshold;
            this.primary = primary;
            this.direct = direct;
            this.progress = progress;
            cancellation = token;
            prompt = model.Codec.Chat(question);
            if (prompt.Length + length > 2048) throw new ArgumentException("입력과 출력의 합을 2,048 토큰 이내로 줄여주세요.");
            DirectoryName = Path.Combine(Home, "runs", DateTime.Now.ToString("yyyyMMdd-HHmmss") +
                                          "-" + Guid.NewGuid().ToString("N").Substring(0, 8));
            Directory.CreateDirectory(DirectoryName);
            File.WriteAllText(Path.Combine(DirectoryName, "settings.txt"),
                String.Format(CultureInfo.InvariantCulture,
                "IQ4_XS/Q4_K, T1, greedy, context=2048, prefill=128, kv=fp16, repeatable=1, pcie_frac=0, prefill_cpu_share=0, adapt_overlap=0, spec_fixed=1\r\n" +
                "prompt={0} max_new={1} workers={2} reserve_mib={3} tier_mib={4} after={5} primary={6} direct={7}\r\n",
                prompt.Length, length, workers, reserve, tier, threshold, primary, direct));
        }
        static string Read(string folder, string file) {
            string path = Path.Combine(folder, file);
            if (!File.Exists(path)) return "";
            try {
                using (var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                using (var r = new StreamReader(f, Encoding.UTF8)) return r.ReadToEnd();
            } catch (IOException) { return ""; }
        }
        static string Tail(string text, int lines) {
            string[] parts = text.Replace("\r", "\n").Split(new char[] { '\n' }, StringSplitOptions.RemoveEmptyEntries);
            return String.Join("\r\n", parts.Skip(Math.Max(0, parts.Length - lines)).Select(x =>
                x.Length <= 240 ? x : x.Substring(0, 236) + " ..."));
        }
        internal Result Run(int mode, int[] reference = null, bool replay = false, bool budget = false) {
            if (replay && mode != 0) throw new ArgumentException("The control must use Strata.");
            string name = replay ? "baseline_repeat" : Names[mode];
            if (budget && mode != 0 && mode != 2) throw new ArgumentException("Invalid budget pass");
            if (budget) name = "budget_" + name;
            int slots = budget && mode == 0 ? Result.BudgetSlots(primary,tier) : primary;
            cancellation.ThrowIfCancellationRequested();
            string dir = Path.Combine(DirectoryName, name);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "prompt.ids"), String.Join(",", prompt), Encoding.ASCII);
            if (reference != null) File.WriteAllText(Path.Combine(dir, "reference.ids"), String.Join(",", reference), Encoding.ASCII);
            // A fresh copy of this GUI process isolates CUDA and Strata globals.
            // Options are typed, no shell, child command strings or external scripts.
            var info = new ProcessStartInfo(Application.ExecutablePath) {
                WorkingDirectory = dir, UseShellExecute = false, CreateNoWindow = true
            };
            var env = info.EnvironmentVariables;
            foreach (var key in env.Keys.Cast<string>().ToArray()) {
                if (key.StartsWith("STRATA_", StringComparison.OrdinalIgnoreCase) ||
                    key.StartsWith("VRAMLIFT_QWEN4_", StringComparison.OrdinalIgnoreCase)) env.Remove(key);
            }
            env["VL_DESKTOP_RUN"] = "1";
            env["VL_PACK"] = model.Pack;
            env["VL_TRUNK"] = model.Trunk;
            env["VL_PLE"] = model.Ple;
            env["VL_PROFILE"] = model.Profile;
            env["VL_MODE"] = mode.ToString();
            env["VL_COUNT"] = length.ToString();
            env["VL_WORKERS"] = workers.ToString();
            env["VL_RESERVE"] = reserve.ToString();
            env["VL_TIER"] = tier.ToString();
            env["VL_AFTER"] = threshold.ToString();
            env["VL_PRIMARY"] = slots.ToString();
            env["VL_DIRECT"] = direct.ToString();
            int rc;
            using (var process = Process.Start(info)) {
                var watch = Stopwatch.StartNew();
                string last = "";
                TimeSpan changed = TimeSpan.Zero;
                while (!process.WaitForExit(750)) {
                    if (cancellation.IsCancellationRequested) {
                        try { process.Kill(); } catch (InvalidOperationException) { }
                        process.WaitForExit();
                        cancellation.ThrowIfCancellationRequested();
                    }
                    string err = Read(dir, "stderr.log");
                    string line = Tail(err, 1);
                    if (line != last) { last = line; changed = watch.Elapsed; }
                    // Stop only this app's isolated trial if its logging stops.
                    var idle = (watch.Elapsed - changed).TotalSeconds;
                    if (idle > (err.Contains("captured the 1-token window") ? 90 : 300)) {
                        try { process.Kill(); } catch (InvalidOperationException) { }
                        process.WaitForExit();
                        throw new TimeoutException(name + " 진행 중단 · " + Tail(err, 5));
                    }
                    if (line.Length == 0) line = "모델과 CUDA 런타임을 준비하고 있습니다.";
                    progress(name + "  ·  " + (int)watch.Elapsed.TotalSeconds + "초  ·  " + line);
                }
                rc = process.ExitCode;
            }
            cancellation.ThrowIfCancellationRequested();
            string stdout = Read(dir, "stdout.log"), stderr = Read(dir, "stderr.log");
            string detail = Read(dir, "error.log") + "\r\n" + Tail(stderr, 6);
            if (rc != 0) throw new InvalidOperationException(name + " 종료 코드 0x" + rc.ToString("X8") + detail);
            try {
                Result parsed = Result.Parse(stdout, stderr, mode, length, direct);
                if (slots > 0 && parsed.Slots != slots)
                    throw new InvalidDataException("고정한 GPU 전문가 수와 실제 사용한 수가 다릅니다.");
                return parsed;
            }
            catch (Exception ex) {
                throw new InvalidDataException(ex.Message + "\r\n" + Tail(stdout, 5) + detail, ex);
            }
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool SetDefaultDllDirectories(uint flags);
        [DllImport("VRAMLift.Native.dll", CharSet = CharSet.Unicode, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        static extern int vl_generate(string pack, string trunk, string ple, string profile,
                                      int mode, int count, int workers, int reserve, int tier, int after, int primary, int direct);
        static string Option(string key) { return Environment.GetEnvironmentVariable("VL_" + key); }
        static int Number(string key) { return Int32.Parse(Option(key), CultureInfo.InvariantCulture); }
        internal static int Worker() {
            int result = 13;
            var thread = new Thread(delegate() {
                try {
                    if (!SetDefaultDllDirectories(0x0200 | 0x0800)) throw new System.ComponentModel.Win32Exception();
                    result = vl_generate(Option("PACK"), Option("TRUNK"), Option("PLE"), Option("PROFILE"),
                                         Number("MODE"), Number("COUNT"), Number("WORKERS"),
                                         Number("RESERVE"), Number("TIER"), Number("AFTER"), Number("PRIMARY"), Number("DIRECT"));
                } catch (Exception ex) {
                    using (var f = new FileStream("error.log", FileMode.CreateNew, FileAccess.Write))
                    using (var w = new StreamWriter(f)) w.WriteLine(ex.ToString());
                }
            }, 8 << 20);
            thread.Start();
            thread.Join();
            return result;
        }
    }
}
