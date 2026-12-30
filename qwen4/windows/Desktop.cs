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
        readonly CheckBox budget = new CheckBox(), control = new CheckBox(), suite = new CheckBox();
        readonly string[] prompts;
        readonly ComboBox samples = new ComboBox(), layout = new ComboBox(), placement = new ComboBox();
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
            Text = "VRAMLift  ·  Qwen4-35B-A3B   /   CUDA graph r5b   /   재현 모드";
            Font = new Font("Malgun Gothic", 10.25f);
            BackColor = Color.FromArgb(244, 248, 250);
            ForeColor = Ink;
            AutoScaleMode = AutoScaleMode.None;
            ClientSize = new Size(954, 758);
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            Place(new Label(), 20, 13, 506, 36, "VRAMLift    /    Qwen4-35B-A3B").Font = new Font(Font.FontFamily, 17, FontStyle.Bold);
            Place(suite, 535, 20, 238, 29, "기본 질문 4개 순차 비교");
            suite.CheckedChanged += delegate {
                question.ReadOnly = suite.Checked;
                samples.Enabled = !suite.Checked;
                ask.Enabled = !suite.Checked && model != null;
                compare.Text = Caption();
            };
            ButtonAt(pick, "Strata 폴더", 780, 15, 152, Ink);
            Place(modelInfo, 22, 56, 910, 30);
            modelInfo.AutoEllipsis = true;
            modelInfo.ForeColor = Teal;
            LabelAt("단일 요청   /   Greedy   /   SD 끔", 22, 85, 222);
            Place(control, 250, 81, 203, 29, "Strata 반복 대조");
            control.Checked = true;
            control.CheckedChanged += delegate { compare.Text = Caption(); };
            Place(layout, 456, 81, 234, 29);
            layout.DropDownStyle = ComboBoxStyle.DropDownList;
            layout.Items.AddRange(new object[] { "무손실 압축 · gate/up", "원본 · gate/up", "원본 · gate/up/down", "기본 슬롯 공유 · 실험" });
            layout.SelectedIndex = 2;
            Place(samples, 702, 79, 230, 29);
            samples.DropDownStyle = ComboBoxStyle.DropDownList;
            samples.Items.AddRange(new object[] { "기본 · 하늘과 빛", "일반 · 여행 계획", "코드 · 비동기 처리", "추론 · 동전 문제" });
            Box(question, 113, 72, false);
            question.MaxLength = 4096;
            question.Text = "하늘은 왜 파란색인지 초등학생이 이해할 수 있도록 세 가지 이유를 들어 설명해 주세요.";
            prompts = new string[] {
                question.Text,
                "부모님과 함께 가는 제주도 2박 3일 여행 일정을 아침과 오후로 나눠서 작성해 주세요. 비가 올 경우의 대안도 넣어 주세요.",
                "Explain how async and await work in Python. Show a small example with concurrent tasks and describe what happens if one of them raises an exception.",
                "모양이 같은 동전 12개 가운데 하나만 무게가 다르고, 더 무거운지 가벼운지는 모릅니다. 양팔저울 세 번만 사용해 그 동전을 찾는 방법을 단계별로 설명해 주세요."
            };
            samples.SelectedIndexChanged += delegate { if (samples.SelectedIndex >= 0) question.Text = prompts[samples.SelectedIndex]; };
            samples.SelectedIndex = 0;
            Number(length, "출력 토큰", 22, 1, 1024, 32, 512);
            Number(workers, "CPU 작업자", 148, 1, 64, 1, 5);
            Number(reserve, "여유 MiB", 274, 512, 4096, 128, 1024);
            Number(tier, "캐시 한도 MiB", 400, 2, 6144, 13, 2028);
            Number(after, "등록 기준 횟수", 526, 1, 100, 1, 3);
            Number(primary, "기본 GPU 슬롯", 652, 128, 4352, 8, 3104);
            ButtonAt(stop, "중지", 780, 212, 152, Color.FromArgb(120, 68, 58));
            ButtonAt(compare, "Strata와 비교    ·    4회 실행", 22, 267, 446, Teal);
            ButtonAt(ask, "VRAMLift로 답변 생성", 480, 267, 452, Ink);
            Place(status, 22, 315, 910, 30);
            status.AutoEllipsis = true;
            Box(metrics, 348, 168, true);
            metrics.Font = new Font(Font.FontFamily, 9.5f);
            Place(report, 22, 524, 910, 28, "생성 결과     ·     가중치 지표는 호스트의 논리적 전문가 읽기량입니다. 공유 모드는 전송용 읽기도 포함합니다.");
            Box(answer, 554, 138, true);
            Place(budget, 22, 694, 438, 28, "같은 가중치 용량의 Strata도 비교 (+2회)");
            LabelAt("캐시 배정", 462, 695, 93);
            Place(placement, 557, 693, 375, 29);
            placement.DropDownStyle = ComboBoxStyle.DropDownList;
            // Exact 7,072 MiB expert arena splits. Manual edits remain available.
            int[] choices = { 4096, 3584, 3104, 2304, 1536, 1024, 640 };
            placement.Items.Add("직접 입력");
            foreach (int slots in choices)
                placement.Items.Add(String.Format("{0:N0} 슬롯  +  {1:N0} MiB", slots, (4352-slots)*13/8));
            bool selecting = false;
            placement.SelectedIndexChanged += delegate {
                if (placement.SelectedIndex < 1) return;
                int slots = choices[placement.SelectedIndex-1];
                selecting = true;
                primary.Value = slots;
                tier.Value = (4352-slots)*13/8;
                selecting = false;
            };
            EventHandler edited = delegate { if (!selecting) placement.SelectedIndex = 0; };
            primary.ValueChanged += edited;
            tier.ValueChanged += edited;
            placement.SelectedIndex = 3;
            layout.SelectedIndexChanged += delegate {
                bool share = layout.SelectedIndex == 3;
                if (share) {
                    placement.SelectedIndex = 0;
                    primary.Value = 4352;
                    tier.Value = 2912;  // at most 1,792 shared slots
                } else placement.SelectedIndex = 3;
                budget.Checked = !share;
                AdaptLayout();
            };
            layout.SelectedIndex = 3;
            budget.CheckedChanged += delegate { compare.Text = Caption(); };
            compare.Text = Caption();
            LabelAt("실행별 토큰 ID와 로그는 앱 폴더 아래 runs에 저장됩니다. 기존 모델 파일은 읽기 전용입니다.", 22, 725, 910);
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
        string Caption() {
            int count = (control.Checked ? 4 : 3) + (budget.Checked ? 2 : 0);
            return suite.Checked ? "기본 질문 4개 비교    ·    총 " + (4*count) + "회 실행"
                                 : "Strata와 비교    ·    " + count + "회 실행";
        }
        void AdaptLayout() {
            bool share = layout.SelectedIndex == 3;
            placement.Enabled = budget.Enabled = !busy && !share;
            budget.Text = share ? "기본 슬롯 공유 · 추가 가중치 공간 0 MiB" : "같은 가중치 용량의 Strata도 비교 (+2회)";
        }
        void SetBusy(bool value) {
            busy = value;
            suite.Enabled = control.Enabled = layout.Enabled = placement.Enabled = budget.Enabled = pick.Enabled = !value;
            samples.Enabled = !value && !suite.Checked;
            compare.Enabled = !value && model != null;
            ask.Enabled = compare.Enabled && !suite.Checked;
            stop.Enabled = value && cancellation != null;
            question.ReadOnly = value || suite.Checked;
            foreach (var n in new[] { length, workers, reserve, tier, after, primary }) n.Enabled = !value;
            AdaptLayout();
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
                status.Text = "재현 모드    ·    기준 실행과 비교 실행 후 기준 토큰을 따라 다음 토큰 예측을 검증합니다.";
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
            string[] list = suite.Checked && benchmark ? prompts : new[] { question.Text };
            string series = null, table = Result.Columns + "\r\n";
            Engine job = null;
            try {
                int format = layout.SelectedIndex;
                if (format == 3) table = Result.Columns + Result.ExtraColumns + "\r\n";
                if (format == 3 && (budget.Checked || tier.Value*8 > primary.Value*13))
                    throw new InvalidOperationException("공유 한도가 기본 슬롯 전체 용량보다 큽니다.");
                if (benchmark && budget.Checked) Result.BudgetSlots((int)primary.Value, (int)tier.Value);
                for (int i = 0; i < list.Length; ++i) {
                    cancellation.Token.ThrowIfCancellationRequested();
                    metrics.Clear(); answer.Clear();
                    string part = (i+1) + "/" + list.Length + "    ";
                    status.Text = part + "입력 준비 중";
                    Add(String.Format("{0}재현 모드     {1}    출력 {2}    캐시 {3} MiB    등록 기준 {4}회",
                        part, layout.Text, length.Value, tier.Value, after.Value));
                    job = null;
                    job = new Engine(model, list[i], (int)length.Value, (int)workers.Value,
                                     (int)reserve.Value, (int)tier.Value, (int)after.Value, (int)primary.Value, format,
                                     line => BeginInvoke(new Action(() => status.Text = part + line)), cancellation.Token);
                    if (benchmark) {
                        if (series == null) series = Path.Combine(job.DirectoryName, "measurements.txt");
                        var baseline = await Task.Run(() => job.Run(0));
                        ShowRun("Strata 기본", baseline);
                        answer.Text = model.Codec.Decode(baseline.Ids).Replace("\r\n", "\n").Replace("\n", "\r\n");
                        var candidate = await Task.Run(() => job.Run(1));
                        ShowRun("VRAMLift", candidate);
                        answer.Text = model.Codec.Decode(candidate.Ids).Replace("\r\n", "\n").Replace("\n", "\r\n");
                        var audit = await Task.Run(() => job.Run(2, baseline.Ids));
                        Add(Result.Compare(baseline, candidate, audit));
                        Result again = null;
                        if (control.Checked) {
                            again = await Task.Run(() => job.Run(0, null, true));
                            Add(Result.Control(baseline, again));
                        }
                        table += Result.Row(Array.IndexOf(prompts,list[i])+1, (int)tier.Value, (int)after.Value, format,
                                            baseline, candidate, audit, again) + "\r\n";
                        File.WriteAllText(series, table);
                        if (budget.Checked) {
                            var larger = await Task.Run(() => job.Run(0, null, false, true));
                            ShowRun("Strata 동일 용량", larger);
                            var followed = await Task.Run(() => job.Run(2, larger.Ids, false, true));
                            Add(Result.Compare(larger, candidate, followed, (int)tier.Value));
                            table += Result.Row(Array.IndexOf(prompts,list[i])+1, (int)tier.Value, (int)after.Value,
                                                format, larger, candidate, followed, null) + "\r\n";
                            File.WriteAllText(series, table);
                        }
                    } else {
                        var run = await Task.Run(() => job.Run(3));
                        ShowRun("VRAMLift", run);
                        if (!run.Enabled) Add("이 응답에서는 추가 GPU 캐시에 적중한 전문가가 없습니다.");
                        answer.Text = model.Codec.Decode(run.Ids).Replace("\r\n", "\n").Replace("\n", "\r\n");
                    }
                    File.WriteAllText(Path.Combine(job.DirectoryName, "summary.txt"), metrics.Text);
                    status.Text = "완료    ·    " + (series ?? job.DirectoryName);
                }
                if (list.Length > 1) {
                    answer.Text = table;
                    answer.Select(0,0);
                    answer.ScrollToCaret();
                }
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
