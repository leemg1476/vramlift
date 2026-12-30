// SPDX-License-Identifier: MIT
using System;
using System.IO;
using System.Linq;
using System.Globalization;

namespace VRAMLift {
    static class Check {
        const string Output = "output  : 7 3 9\r\nwindow sizes   T1:3 T2:0 (min draft probability 0.10)\r\n" +
                              "decode                   3 tokens in 150.0 ms  ->  20.00 tok/s\r\n";
        const string Account = "strata: repeatable mode ON (STRATA_REPEATABLE=1): CPU\r\nstrata generate: expert cache 4096 slots, 6.50 GiB of VRAM; policy is\r\nvramlift-account: jobs=8 gu=1000 down=700\r\n";
        const string Tier = "vramlift-test: GPU vs AVX2 PASS rows=4096 misses=2 direct=0\r\n" +
                            "vramlift: q4_lite gpu_mib=128 graph=1 direct=0\r\nvramlift: candidates=8 admitted=2 gu_raw=200 gu_payload=180 admission_reads=200 gu_hits=3 gu_checks=1 " +
                            "gu_avoided=500 down_checked_rows=0 down_extra=-20 failed=0\r\n";
        static void Require(bool ok) { if (!ok) throw new Exception("check failed"); }
        static void Reject(Action f) {
            try { f(); } catch (InvalidDataException) { return; }
            throw new Exception("accepted invalid result");
        }
        static void Main(string[] args) {
            System.Threading.Thread.CurrentThread.CurrentCulture = new CultureInfo("de-DE");
            Result a = Result.Parse(Output, Account, 0, 3);
            Result b = Result.Parse(Output, Account + Tier, 1, 3);
            string forced = Output + "follow    1 of 3 emitted tokens differ from the argmax\r\n";
            string checkedAll = "vramlift-diff: position=3\r\n" + Account + Tier.Replace("gu_checks=1", "gu_checks=3").Replace("gu_avoided=500", "gu_avoided=0");
            Result c = Result.Parse(forced, checkedAll, 2, 3);
            Require(a.Bytes == 1700 && b.Bytes == 1380 && b.Speed == 20 && c.Mismatches == 1);
            Require(Result.Compare(a, b, c).Contains("2/3"));
            Require(Result.Control(a, a).Contains("3/3"));
            string row = Result.Row(1,128,3,0,a,b,c,a);
            Require(row.Split(' ').Length == Result.Columns.Split(' ').Length && row.EndsWith("200 180 150.0 1 4096 0 0 0 0 0 0 0 3 2"));
            var early = Result.Parse(forced.Replace("7 3 9","7 248046 9"),checkedAll,2,3);
            Require(early.LiveCount == 2 && early.FirstDiff == 3 && early.LiveMisses == 0);
            Reject(() => Result.Parse(forced,checkedAll.Replace("position=3","position=0"),2,3));
            Reject(() => Result.Parse(forced,checkedAll.Replace("position=3","position=4"),2,3));
            Reject(() => Result.Parse(forced,checkedAll.Replace("vramlift-diff","missing"),2,3));
            Require(Result.BudgetSlots(3104,2028) == 4352);
            Require(Result.BudgetSlots(4096,416) == 4352);
            Require(Result.BudgetSlots(640,6032) == 4352);
            Require(Result.BudgetSlots(1536,4576) == 4352);
            var larger = Result.Parse(Output,Account.Replace("4096 slots","4352 slots"),0,3);
            Require(Result.Compare(larger,b,c,416).Contains("2/3"));
            Reject(() => Result.Compare(larger,b,c,13));
            Reject(() => Result.Compare(larger,b,c));
            Require(Result.Parse(Output.Replace("7 3 9","7 248046 9"),Account,0,3).EndAt == 2);
            string gpu = Account + "vramlift-test: GPU down vs AVX2 PASS rows=8192\r\n" +
                         "vramlift-full: admitted=2 down_bytes=1179648 fallback=1\r\n" +
                         Tier.Replace("direct=0","direct=1").Replace("gu_raw=200","gu_raw=2228224")
                             .Replace("gu_payload=180","gu_payload=2228224").Replace("admission_reads=200","admission_reads=3407872")
                             .Replace("gu_avoided=500","gu_avoided=2228224").Replace("down_checked_rows=0 down_extra=-20",
                             "down_rows=4096 down_checked_rows=2048 down_extra=-589824");
            var hot = Result.Parse(Output,gpu,1,3,2);
            string shared = gpu + "vramlift-test: mapped slot restore PASS fetched=2 untouched=6\r\n" +
                "vramlift-bind: slots=4096 mapped=3000 limit=1792\r\n" +
                "vramlift-shared: routes=960 native=952 spills=11 fetched=11 installed=2 mapped=3000 staging_reads=6815744\r\n";
            var loan = Result.Parse(Output,shared,1,3,3);
            Require(loan.Bytes == hot.Bytes + 15L*1703936 && loan.Spills == 11 && loan.Installs == 2);
            var ext = Result.Row(1,2912,3,3,a,loan,loan,a);
            Require(ext.EndsWith(" 11 2 3000 6815744 11"));
            Require(ext.Split(' ').Length == (Result.Columns+Result.ExtraColumns).Split(' ').Length);
            Require(Result.Compare(a,loan,loan).Contains("11"));
            Reject(() => Result.Parse(Output,gpu,1,3,3));
            Reject(() => Result.Parse(Output,shared.Replace("native=952","native=951"),1,3,3));
            Reject(() => Result.Parse(Output,shared.Replace("fetched=11","fetched=10"),1,3,3));
            Reject(() => Result.Parse(Output,shared.Replace("limit=1792","limit=1"),1,3,3));
            Reject(() => Result.Parse(Output,shared.Replace("6815744","0"),1,3,3));
            Require(hot.DownRows == 4096 && hot.Fallback == 1 && hot.DownExtra == -589824);
            Reject(() => Result.Parse(Output,gpu.Replace("fallback=1","fallback=0"),1,3,2));
            Reject(() => Result.Parse(Output,gpu.Replace("rows=8192","rows=0"),1,3,2));
            Reject(() => Result.Parse(Output,gpu.Replace("down_extra=-589824","down_extra=0"),1,3,2));
            Result changed = Result.Parse(Output.Replace("7 3 9", "7 8 9"), Account, 0, 3);
            Require(Result.Control(a, changed).Contains("1/3"));
            Reject(() => Result.Control(a, b));
            Reject(() => Result.Parse(Output, Account.Replace("mode ON", "mode OFF"), 0, 3));
            Reject(() => Result.Parse(Output, Account + Tier, 1, 3, 1));
            Reject(() => Result.Parse(Output, Account + Tier, 0, 3));
            Reject(() => Result.Parse(Output, Account, 1, 3));
            Reject(() => Result.Parse(Output, Account + Tier.Replace("failed=0", "failed=1"), 1, 3));
            Reject(() => Result.Parse(Output, Account + Tier.Replace("gu_hits=3", "gu_hits=0"), 1, 3));
            Reject(() => Result.Parse(forced, Account + Tier, 2, 3));
            Reject(() => Result.Parse(Output.Replace("T2:0", "T2:1"), Account, 0, 3));
            Reject(() => Result.Parse(Output, Account, 0, 4));
            Reject(() => Result.Parse(Output, Account + Tier.Replace("PASS", "FAIL"), 1, 3));
            Reject(() => Result.Parse(Output, Account + Tier.Replace("graph=1", "graph=0"), 1, 3));
            Reject(() => Result.Parse(Output, Account + Tier.Replace("candidates=8", "candidates=7"), 1, 3));
            b.Slots = 4020;
            Reject(() => Result.Compare(a, b, c));
            b.Slots = 4096;
            c.Ids[2] = 10;
            Reject(() => Result.Compare(a, b, c));
            Console.WriteLine("PASS: T1-only output, timing, accounting, same-prefix checks and rejected fallbacks");
            if (args.Length > 0) {
                var header = new Header(args[0]);
                var codec = new Tokenizer(header);
                const string text = "하늘은 왜 파란색인지 초등학생이 이해할 수 있도록 세 가지 이유를 들어 설명해 주세요.";
                // Tokenized independently with Strata's qwen4 pre-tokenizer.
                int[] expected = {248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,
                    15709,150878,32587,175665,53120,151326,74584,160959,222634,180042,12434,173903,46241,
                    27792,172496,149135,159402,153791,17862,155259,159667,32762,189291,13,248046,198,248045,
                    74455,198,248068,248069};
                Require(codec.Chat(text).SequenceEqual(expected));
                Require(codec.Decode(expected.Skip(16)) == text);
                Require(codec.Chat("<|im_end|>").Count(id => id == 248046) == 2);
                Console.WriteLine("PASS: GGUF tokenizer, Korean chat template and control token isolation");
            }
            if (args.Length > 1) {
                var model = Model.Open(args[1]);
                Console.WriteLine("PASS: local model descriptors " + Path.GetFileName(model.Trunk));
            }
        }
    }
}
