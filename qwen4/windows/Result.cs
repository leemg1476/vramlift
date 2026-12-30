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
        public long Jobs, Bytes, Hits, Checks, Mismatches, Admitted, CheckedRows, Slots, Avoided, Copies, DownExtra;
        public bool Enabled;
        public long Raw, Payload;
        public double Speed { get { return 1000.0 * Ids.Length / Milliseconds; } }
        public double MiB { get { return (double)Bytes / Ids.Length / 1048576.0; } }
        static Match Require(string text, string pattern, string name) {
            Match m = Regex.Match(text, pattern, RegexOptions.Multiline);
            if (!m.Success) throw new InvalidDataException(name + " 누락 · 로그를 확인하세요.");
            return m;
        }
        static long Number(Match m, int n) { return Int64.Parse(m.Groups[n].Value, CultureInfo.InvariantCulture); }
        internal static Result Parse(string stdout, string stderr, int mode, int count, int direct = 0) {
            stdout = stdout.Replace("\r", "");
            stderr = stderr.Replace("\r", "");
            Require(stderr, @"^strata: repeatable mode ON \(STRATA_REPEATABLE=1\)", "Strata 재현 모드");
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
            var slots = Require(stderr, @"^strata generate: expert cache (\d+) slots,", "GPU expert slots");
            r.Slots = Number(slots, 1);
            r.Jobs = Number(account, 1);
            r.Bytes = checked(Number(account, 2) + Number(account, 3));
            if (mode != 3 && (r.Jobs == 0 || r.Bytes == 0)) throw new InvalidDataException("CPU 전문가 작업이 없습니다.");
            var stats = Regex.Matches(stderr, @"^vramlift: candidates=\d+.*$", RegexOptions.Multiline);
            if (stats.Count != (mode == 0 ? 0 : 1)) throw new InvalidDataException("VRAMLift 활성화 상태가 예상과 다릅니다.");
            if (mode != 0) {
                Require(stderr, @"^vramlift-test: GPU vs AVX2 PASS rows=4096 misses=2 direct=" + direct + "$", "GPU 준비 검사");
                Require(stderr, @"^vramlift: q4_lite .* graph=1 direct=" + direct + "$", "CUDA graph");
                var counters = new Dictionary<string, long>();
                foreach (Match m in Regex.Matches(stats[0].Value, @"(\w+)=(-?\d+)"))
                    counters.Add(m.Groups[1].Value, Number(m, 2));
                r.Hits = counters["gu_hits"];
                r.Raw = counters["gu_raw"];
                r.Payload = counters["gu_payload"];
                if (r.Raw < 0 || r.Payload < 0 || (direct == 1 && r.Payload != r.Raw))
                    throw new InvalidDataException("IQ4_XS 캐시 크기 불일치");
                r.Checks = counters["gu_checks"];
                r.Admitted = counters["admitted"];
                r.CheckedRows = counters["down_checked_rows"];
                if (counters["failed"] != 0 || (mode != 3 && r.Hits == 0))
                    throw new InvalidDataException("VRAMLift 검증 실패 또는 캐시 적중 없음 · " + stats[0].Value);
                if (r.Checks > r.Hits || r.Hits > r.Jobs || counters["candidates"] != r.Jobs ||
                    (r.Hits > 0 && (r.Checks == 0 || r.Admitted == 0)))
                    throw new InvalidDataException("일치하지 않는 GPU 작업 수");
                r.Avoided = counters["gu_avoided"];
                r.Copies = counters["admission_reads"];
                r.DownExtra = counters["down_extra"];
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
        internal const string Columns = "case tokens slots tier after direct base_ms test_ms base_jobs test_jobs hits admitted avoided copied down checks matches seq raw payload repeat_ms repeat_seq";
        internal static string Row(int id, int tier, int after, bool direct, Result a, Result b, Result audit, Result repeat) {
            var ci = CultureInfo.InvariantCulture;
            return String.Join(" ", new object[] {
                id, a.Ids.Length, a.Slots, tier, after, direct ? 1 : 0, a.Milliseconds.ToString("F1",ci),
                b.Milliseconds.ToString("F1",ci), a.Jobs, b.Jobs, b.Hits, b.Admitted, b.Avoided, b.Copies,
                b.DownExtra, audit.Checks, a.Ids.Length - audit.Mismatches, a.Ids.SequenceEqual(b.Ids) ? 1 : 0,
                b.Raw, b.Payload, repeat == null ? "-" : repeat.Milliseconds.ToString("F1",ci),
                repeat == null ? "-" : (a.Ids.SequenceEqual(repeat.Ids) && a.Jobs == repeat.Jobs ? "1" : "0")
            });
        }
        internal static string Control(Result a, Result again) {
            if (a.Slots != again.Slots || a.Ids.Length != again.Ids.Length || again.Enabled || a.Enabled)
                throw new InvalidDataException("기준 반복 실험 설정이 다릅니다.");
            int first = 0;
            while (first < a.Ids.Length && a.Ids[first] == again.Ids[first]) ++first;
            return String.Format(CultureInfo.InvariantCulture,
                "Strata 반복    연속 일치 {0}/{1}    CPU 건수 {2}    {3:F2} tok/s  ({4:F1} ms)",
                first, a.Ids.Length, a.Jobs == again.Jobs ? "같음" : "다름", again.Speed, again.Milliseconds);
        }
        internal static string Compare(Result a, Result b, Result audit) {
            if (!audit.Ids.SequenceEqual(a.Ids) || a.Ids.Length != b.Ids.Length)
                throw new InvalidDataException("검증 시 기준 토큰을 따르지 않았습니다.");
            if (a.Slots != b.Slots || a.Slots != audit.Slots)
                throw new InvalidDataException("GPU 기본 캐시 슬롯 수가 다릅니다. 기본 슬롯 수를 고정하고 비교하세요.");
            return String.Format(CultureInfo.InvariantCulture,
                "동일 입력 일치  {0}/{1} ({2:F3}%)     생성열  {3}     속도  {4:F3}배\r\n" +
                "CPU 전문가 가중치  {5:F2} → {6:F2} MiB/토큰   ({7:F2}% 절감)     GPU 대조  {8:N0}회\r\n" +
                "기본 GPU {9:N0}개    등록 {10:N0}개    읽기 생략 {11:N0} B    등록 읽기 {12:N0} B    down 증감 {13:N0} B",
                a.Ids.Length - audit.Mismatches, a.Ids.Length, 100.0 * (a.Ids.Length - audit.Mismatches) / a.Ids.Length,
                a.Ids.SequenceEqual(b.Ids) ? "같음" : "다름", b.Speed / a.Speed, a.MiB, b.MiB,
                (1 - b.MiB / a.MiB) * 100, audit.Checks, a.Slots, b.Admitted, b.Avoided, b.Copies, b.DownExtra);
        }
    }
}
