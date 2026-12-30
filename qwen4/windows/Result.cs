// SPDX-License-Identifier: MIT
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;

namespace VRAMLift {
    internal sealed class Result {
        public int[] Ids;
        public double Milliseconds;
        public long Jobs, Bytes, Hits, Checks, Mismatches, Admitted, CheckedRows;
        public bool Enabled;
        public double Speed { get { return 1000.0 * Ids.Length / Milliseconds; } }
        public double MiB { get { return (double)Bytes / Ids.Length / 1048576.0; } }
        static Match Require(string text, string pattern, string name) {
            Match m = Regex.Match(text, pattern, RegexOptions.Multiline);
            if (!m.Success) throw new InvalidDataException(name + " 누락 · 로그를 확인하세요.");
            return m;
        }
        static long Number(Match m, int n) { return Int64.Parse(m.Groups[n].Value, CultureInfo.InvariantCulture); }
        internal static Result Parse(string stdout, string stderr, int mode, int count) {
            stdout = stdout.Replace("\r", "");
            stderr = stderr.Replace("\r", "");
            var r = new Result();
            var ids = Require(stdout, @"^output\s*:\s*([0-9 \t]+)$", "output");
            r.Ids = Regex.Matches(ids.Groups[1].Value, @"\d+").Cast<Match>().Select(x => Int32.Parse(x.Value)).ToArray();
            var time = Require(stdout, @"^decode\s+(\d+) tokens in ([0-9.]+) ms", "decode");
            r.Milliseconds = Double.Parse(time.Groups[2].Value, CultureInfo.InvariantCulture);
            if (r.Ids.Length == 0 || r.Ids.Length != Number(time, 1) || !(r.Milliseconds > 0) ||
                r.Ids.Length > count || (mode != 3 && r.Ids.Length != count))
                throw new InvalidDataException("토큰 수 또는 측정 시간이 올바르지 않습니다.");
            var hist = Require(stdout, @"^window sizes\s+(.+)$", "window sizes");
            bool single = false;
            foreach (Match m in Regex.Matches(hist.Groups[1].Value, @"T(\d+):(\d+)")) {
                if (Number(m, 2) == 0) continue;
                if (single || Number(m, 1) != 1 || Number(m, 2) != r.Ids.Length)
                    throw new InvalidDataException("단일 토큰 디코딩 검증 실패");
                single = true;
            }
            if (!single) throw new InvalidDataException("T1 카운터가 없습니다.");
            var account = Require(stderr, @"^vramlift-account: jobs=(\d+) gu=(\d+) down=(\d+)", "CPU expert counters");
            r.Jobs = Number(account, 1);
            r.Bytes = checked(Number(account, 2) + Number(account, 3));
            if (mode != 3 && (r.Jobs == 0 || r.Bytes == 0)) throw new InvalidDataException("CPU 전문가 작업이 없습니다.");
            var stats = Regex.Matches(stderr, @"^vramlift: candidates=\d+.*$", RegexOptions.Multiline);
            if (stats.Count != (mode == 0 ? 0 : 1)) throw new InvalidDataException("VRAMLift 활성화 상태가 예상과 다릅니다.");
            if (mode != 0) {
                var counters = new Dictionary<string, long>();
                foreach (Match m in Regex.Matches(stats[0].Value, @"(\w+)=(-?\d+)"))
                    counters.Add(m.Groups[1].Value, Number(m, 2));
                r.Hits = counters["gu_hits"];
                r.Checks = counters["gu_checks"];
                r.Admitted = counters["admitted"];
                r.CheckedRows = counters["down_checked_rows"];
                if (counters["failed"] != 0 || (mode != 3 && r.Hits == 0))
                    throw new InvalidDataException("VRAMLift 검증 실패 또는 캐시 적중 없음 · " + stats[0].Value);
                r.Enabled = r.Hits > 0;
                r.Bytes = checked(r.Bytes + counters["admission_reads"] - counters["gu_avoided"] + counters["down_extra"]);
                if (r.Bytes < 0) throw new InvalidDataException("잘못된 가중치 바이트 수");
            }
            if (mode == 2) {
                var follow = Require(stdout, @"^follow\s+(\d+) of (\d+) emitted tokens differ from the argmax", "follow");
                r.Mismatches = Number(follow, 1);
                if (Number(follow, 2) != count || r.Mismatches > count || r.Checks != r.Hits)
                    throw new InvalidDataException("동일 입력 검증이 불완전합니다.");
            }
            return r;
        }
        internal static string Compare(Result a, Result b, Result audit) {
            if (!audit.Ids.SequenceEqual(a.Ids) || a.Ids.Length != b.Ids.Length)
                throw new InvalidDataException("검증 시 기준 토큰을 따르지 않았습니다.");
            return String.Format(CultureInfo.InvariantCulture,
                "동일 입력 일치  {0}/{1} ({2:F3}%)     생성열  {3}     속도  {4:F3}배\r\n" +
                "CPU 전문가 가중치  {5:F2} → {6:F2} MiB/토큰   ({7:F2}% 절감)     GPU 대조  {8:N0}회",
                a.Ids.Length - audit.Mismatches, a.Ids.Length, 100.0 * (a.Ids.Length - audit.Mismatches) / a.Ids.Length,
                a.Ids.SequenceEqual(b.Ids) ? "같음" : "다름", b.Speed / a.Speed, a.MiB, b.MiB,
                (1 - b.MiB / a.MiB) * 100, audit.Checks);
        }
    }
}
