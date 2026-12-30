// SPDX-License-Identifier: MIT
using System;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace VRAMLift {
    internal sealed class Desktop : Form {
        static readonly Color Ink = Color.FromArgb(23, 40, 60), Teal = Color.FromArgb(0, 112, 104);
        readonly TextBox question = new TextBox(), answer = new TextBox(), metrics = new TextBox();
        readonly Button pick = new Button(), compare = new Button(), ask = new Button(), stop = new Button();
        readonly Label modelInfo = new Label(), status = new Label(), report = new Label();
        readonly NumericUpDown length = new NumericUpDown(), workers = new NumericUpDown(),
            reserve = new NumericUpDown(), tier = new NumericUpDown(), after = new NumericUpDown();
        readonly NumericUpDown primary = new NumericUpDown();
        readonly CheckBox direct = new CheckBox();
        readonly ComboBox samples = new ComboBox();
        Model model;
        CancellationTokenSource cancellation;
        bool busy;

        [STAThread]
        static int Main() {
            if (Environment.GetEnvironmentVariable("VL_DESKTOP_RUN") == "1") return Engine.Worker();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new Desktop());
            return 0;
        }

        T Place<T>(T element, int x, int y, int w, int h, string text = "") where T : Control {
            element.SetBounds(x, y, w, h);
            element.Text = text;
            Controls.Add(element);
            return element;
        }
        void LabelAt(string text, int x, int y, int w) {
            Place(new Label(), x, y, w, 25, text).TextAlign = ContentAlignment.MiddleLeft;
        }
        void ButtonAt(Button button, string text, int x, int y, int w, Color color) {
            Place(button, x, y, w, 38, text);
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderSize = 0;
            button.BackColor = color;
            button.ForeColor = Color.White;
            button.Cursor = Cursors.Hand;
        }
        void Number(NumericUpDown n, string label, int x, int min, int max, int step, int value) {
            LabelAt(label, x, 194, 124);
            Place(n, x, 221, 112, 29);
            n.Minimum = min; n.Maximum = max; n.Increment = step; n.Value = value;
        }
        void Box(TextBox box, int y, int h, bool read) {
            box.Multiline = true;
            box.ReadOnly = read;
            box.ScrollBars = ScrollBars.Vertical;
            box.BackColor = Color.White;
            box.BorderStyle = BorderStyle.FixedSingle;
            Place(box, 22, y, 910, h);
        }
        Desktop() {
            Text = "VRAMLift  ·  Qwen4-35B-A3B   /   CUDA graph r2";
            Font = new Font("Malgun Gothic", 10.25f);
            BackColor = Color.FromArgb(244, 248, 250);
            ForeColor = Ink;
            AutoScaleMode = AutoScaleMode.None;
            ClientSize = new Size(954, 703);
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            Place(new Label(), 20, 13, 785, 36, "VRAMLift    /    Qwen4-35B-A3B").Font = new Font(Font.FontFamily, 17, FontStyle.Bold);
            ButtonAt(pick, "Strata 폴더", 780, 15, 152, Ink);
            Place(modelInfo, 22, 56, 910, 30);
            modelInfo.AutoEllipsis = true;
            modelInfo.ForeColor = Teal;
            LabelAt("질문     ·     단일 요청     /     Greedy     /     SD 끔", 22, 85, 405);
            Place(direct, 456, 81, 240, 29, "IQ4_XS 원본 캐시 (압축 끔)");
            Place(samples, 702, 79, 230, 29);
            samples.DropDownStyle = ComboBoxStyle.DropDownList;
            samples.Items.AddRange(new object[] { "기본 · 하늘과 빛", "일반 · 여행 계획", "코드 · 비동기 처리", "추론 · 동전 문제" });
            Box(question, 113, 72, false);
            question.MaxLength = 4096;
            question.Text = "하늘은 왜 파란색인지 초등학생이 이해할 수 있도록 세 가지 이유를 들어 설명해 주세요.";
            string[] prompts = {
                question.Text,
                "부모님과 함께 가는 제주도 2박 3일 여행 일정을 아침과 오후로 나눠서 작성해 주세요. 비가 올 경우의 대안도 넣어 주세요.",
                "Explain how async and await work in Python. Show a small example with concurrent tasks and describe what happens if one of them raises an exception.",
                "모양이 같은 동전 12개 가운데 하나만 무게가 다르고, 더 무거운지 가벼운지는 모릅니다. 양팔저울 세 번만 사용해 그 동전을 찾는 방법을 단계별로 설명해 주세요."
            };
            samples.SelectedIndexChanged += delegate { if (samples.SelectedIndex >= 0) question.Text = prompts[samples.SelectedIndex]; };
            samples.SelectedIndex = 0;
            Number(length, "출력 토큰", 22, 1, 1024, 32, 128);
            Number(workers, "CPU 작업자", 148, 1, 64, 1, 5);
            Number(reserve, "여유 MiB", 274, 512, 4096, 128, 1024);
            Number(tier, "추가 GPU MiB", 400, 2, 2048, 64, 128);
            Number(after, "등록 기준 횟수", 526, 1, 100, 1, 3);
            Number(primary, "기본 GPU 슬롯", 652, 128, 4352, 128, 4096);
            ButtonAt(stop, "중지", 780, 212, 152, Color.FromArgb(120, 68, 58));
            ButtonAt(compare, "Strata와 비교    ·    3회 실행", 22, 267, 446, Teal);
            ButtonAt(ask, "VRAMLift로 답변 생성", 480, 267, 452, Ink);
            Place(status, 22, 315, 910, 30);
            status.AutoEllipsis = true;
            Box(metrics, 348, 142, true);
            metrics.Font = new Font(Font.FontFamily, 10);
            Place(report, 22, 498, 910, 28, "생성 결과     ·     가중치 지표는 CPU가 담당한 전문가의 논리적 읽기량입니다.");
            Box(answer, 528, 138, true);
            LabelAt("실행별 토큰 ID와 로그는 앱 폴더 아래 runs에 저장됩니다. 기존 모델 파일은 읽기 전용입니다.", 22, 671, 910);
            pick.Click += delegate {
                using (var dialog = new FolderBrowserDialog { Description = "models와 packs가 들어 있는 Strata 폴더", ShowNewFolderButton = false }) {
                    if (dialog.ShowDialog(this) == DialogResult.OK) LoadModel(dialog.SelectedPath);
                }
            };
            compare.Click += delegate { Run(true); };
            ask.Click += delegate { Run(false); };
            stop.Click += delegate { if (cancellation != null) cancellation.Cancel(); };
            FormClosing += delegate(object sender, FormClosingEventArgs e) {
                if (busy) { e.Cancel = true; if (cancellation != null) cancellation.Cancel(); }
            };
            SetBusy(false);
            Shown += delegate { LoadModel(Path.Combine(Path.GetPathRoot(Environment.SystemDirectory), "AI", "Strata")); };
        }
        void SetBusy(bool value) {
            busy = value;
            samples.Enabled = direct.Enabled = pick.Enabled = !value;
            ask.Enabled = compare.Enabled = !value && model != null;
            stop.Enabled = value && cancellation != null;
            question.ReadOnly = value;
            foreach (var n in new[] { length, workers, reserve, tier, after, primary }) n.Enabled = !value;
        }
        async void LoadModel(string root) {
            model = null;
            SetBusy(true);
            modelInfo.Text = root;
            status.Text = "GGUF 헤더와 토크나이저 확인 중";
            metrics.Clear(); answer.Clear();
            try {
                model = await Task.Run(() => Model.Open(root));
                modelInfo.Text = "준비 완료    ·    40층    /    IQ4_XS + Q4_K    /    " + model.Trunk;
                status.Text = "모델 검사 완료    ·    비교 시 기준 실행, 최적화 실행, 동일 입력 검증을 순서대로 수행합니다.";
                metrics.Text = "Expert pack     " + Path.GetFileName(model.Pack) +
                               "\r\nPLE                  " + Path.GetFileName(model.Ple) +
                               "\r\n프로필              " + Path.GetFileName(model.Profile);
            } catch (Exception ex) {
                status.Text = "모델을 열지 못했습니다. Strata 폴더를 확인하세요.";
                metrics.Text = ex.Message;
            } finally { SetBusy(false); }
        }
        void Add(string line) { metrics.AppendText(line + "\r\n"); }
        void ShowRun(string label, Result r) {
            Add(String.Format("{0}     {1:F2} tok/s      {2:F1} ms      {3}토큰      CPU {4:N0}건      GPU 추가 적중 {5:N0}건",
                              label, r.Speed, r.Milliseconds, r.Ids.Length, r.Jobs, r.Hits));
        }
        async void Run(bool benchmark) {
            if (busy || model == null) return;
            cancellation = new CancellationTokenSource();
            SetBusy(true);
            metrics.Clear(); answer.Clear();
            status.Text = "입력 준비 중";
            Engine job = null;
            try {
                job = new Engine(model, question.Text, (int)length.Value, (int)workers.Value,
                                 (int)reserve.Value, (int)tier.Value, (int)after.Value, (int)primary.Value, direct.Checked ? 1 : 0,
                                 line => BeginInvoke(new Action(() => status.Text = line)), cancellation.Token);
                if (benchmark) {
                    var baseline = await Task.Run(() => job.Run(0));
                    ShowRun("Strata 기본", baseline);
                    answer.Text = model.Codec.Decode(baseline.Ids).Replace("\r\n", "\n").Replace("\n", "\r\n");
                    var candidate = await Task.Run(() => job.Run(1));
                    ShowRun("VRAMLift", candidate);
                    answer.Text = model.Codec.Decode(candidate.Ids).Replace("\r\n", "\n").Replace("\n", "\r\n");
                    var audit = await Task.Run(() => job.Run(2, baseline.Ids));
                    Add(Result.Compare(baseline, candidate, audit));
                } else {
                    var run = await Task.Run(() => job.Run(3));
                    ShowRun("VRAMLift", run);
                    if (!run.Enabled) Add("이 응답에서는 추가 GPU 캐시에 적중한 전문가가 없습니다.");
                    answer.Text = model.Codec.Decode(run.Ids).Replace("\r\n", "\n").Replace("\n", "\r\n");
                }
                File.WriteAllText(Path.Combine(job.DirectoryName, "summary.txt"), metrics.Text);
                status.Text = "완료    ·    " + job.DirectoryName;
            } catch (OperationCanceledException) { status.Text = "실행을 중지했습니다."; }
            catch (Exception ex) {
                status.Text = "실행 오류    ·    " + (job == null ? "" : job.DirectoryName);
                answer.Text = ex.Message;
                if (job != null) File.WriteAllText(Path.Combine(job.DirectoryName, "failure.txt"), metrics.Text + ex.Message);
                answer.Select(0, 0);
                answer.ScrollToCaret();
            } finally {
                cancellation.Dispose();
                cancellation = null;
                SetBusy(false);
            }
        }
    }
}
