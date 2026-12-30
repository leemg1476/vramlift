// SPDX-License-Identifier: MIT
using System;
using System.IO;
using System.Text;
using System.Linq;
using System.Collections.Generic;

namespace VRAMLift {
    // Read only GGUF metadata and tensor descriptors. Never load or rewrite
    // weights here. Strata maps the actual files after this check.
    internal sealed class Header {
        internal sealed class Tensor {
            public int Type;
            public long[] Shape;
            public long Offset;
        }
        readonly Dictionary<string, Tensor> tensors = new Dictionary<string, Tensor>();
        readonly Dictionary<string, object> fields = new Dictionary<string, object>();
        readonly long data, length;
        internal readonly string[] Tokens, Merges;
        static readonly UTF8Encoding Utf8 = new UTF8Encoding(false, true);

        static int Count(BinaryReader r, int limit) {
            long n = r.ReadInt64();
            if (n < 0 || n > limit) throw new InvalidDataException("GGUF length outside supported range");
            return (int)n;
        }
        static string ReadString(BinaryReader r) {
            int n = Count(r, 4 << 20);
            if (r.BaseStream.Position + n > (64 << 20)) throw new InvalidDataException("GGUF metadata too large");
            byte[] b = r.ReadBytes(n);
            if (b.Length != n) throw new EndOfStreamException();
            return Utf8.GetString(b);
        }
        static object Value(BinaryReader r, int type, bool strings) {
            switch (type) {
                case 0: return r.ReadByte();
                case 1: return r.ReadSByte();
                case 2: return r.ReadUInt16();
                case 3: return r.ReadInt16();
                case 4: return r.ReadUInt32();
                case 5: return r.ReadInt32();
                case 6: return r.ReadSingle();
                case 7: return r.ReadBoolean();
                case 8: return ReadString(r);
                case 9:
                    int item = r.ReadInt32(), n = Count(r, 1000000);
                    if (item == 9) throw new InvalidDataException("Nested GGUF array");
                    if (strings && item == 8) {
                        string[] result = new string[n];
                        for (int i = 0; i < n; i++) result[i] = ReadString(r);
                        return result;
                    }
                    for (int i = 0; i < n; i++) Value(r, item, false);
                    return null;
                case 10: return r.ReadUInt64();
                case 11: return r.ReadInt64();
                case 12: return r.ReadDouble();
                default: throw new InvalidDataException("Unknown GGUF field type");
            }
        }
        internal Header(string path) {
            using (var r = new BinaryReader(new FileStream(path, FileMode.Open, FileAccess.Read,
                                                           FileShare.Read, 262144, FileOptions.SequentialScan))) {
                if (r.ReadUInt32() != 0x46554747 || r.ReadUInt32() != 3)
                    throw new InvalidDataException("GGUF v3 파일이 아닙니다. " + Path.GetFileName(path));
                int nt = Count(r, 20000), nk = Count(r, 10000);
                for (int i = 0; i < nk; i++) {
                    string key = ReadString(r);
                    object v = Value(r, r.ReadInt32(), key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
                    fields.Add(key, v);
                    if (key == "tokenizer.ggml.tokens") Tokens = v as string[];
                    if (key == "tokenizer.ggml.merges") Merges = v as string[];
                }
                for (int i = 0; i < nt; i++) {
                    string name = ReadString(r);
                    int rank = r.ReadInt32();
                    if (rank < 1 || rank > 4) throw new InvalidDataException("Invalid GGUF tensor rank");
                    long[] shape = new long[rank];
                    for (int j = 0; j < rank; j++) shape[j] = r.ReadInt64();
                    tensors.Add(name, new Tensor { Shape = shape, Type = r.ReadInt32(), Offset = r.ReadInt64() });
                }
                long align = Integer("general.alignment", 32);
                if (align < 1 || align > 4096) throw new InvalidDataException("Invalid alignment");
                data = (r.BaseStream.Position + align - 1) / align * align;
                length = r.BaseStream.Length;
            }
        }
        long Integer(string key, int fallback = -1) {
            object value;
            return fields.TryGetValue(key, out value) ? Convert.ToInt64(value) : fallback;
        }
        internal bool IsQwenTokenizer {
            get { object pre;
                return fields.TryGetValue("tokenizer.ggml.pre", out pre) && (pre as string) == "qwen4"
                    && Tokens != null && Tokens.Length == 248320 && Merges != null && Merges.Length > 200000;
            }
        }
        void TensorCheck(string name, int type, long bytes, params long[] shape) {
            Tensor t;
            if (!tensors.TryGetValue(name, out t) || t.Type != type || !shape.SequenceEqual(t.Shape)
                || t.Offset < 0 || t.Offset > length - data - bytes)
                throw new InvalidDataException("텐서 형식 또는 파일 길이 오류 · " + name);
        }
        internal void CheckTrunk() {
            object arch;
            if (!fields.TryGetValue("general.architecture", out arch) || (arch as string) != "qwen4exp" ||
                Integer("qwen4exp.block_count") != 40 || Integer("qwen4exp.embedding_length") != 2048 ||
                Integer("qwen4exp.expert_count") != 256 || Integer("qwen4exp.expert_used_count") != 8 ||
                Integer("qwen4exp.expert_feed_forward_length") != 512)
                throw new InvalidDataException("40층 Qwen4-35B-A3B trunk가 필요합니다.");
            for (int i = 0; i < 40; i++) {
                string prefix = "blk." + i + ".ffn_";
                TensorCheck(prefix + "gate_exps.weight", 23, 136L << 20, 2048, 512, 256);
                TensorCheck(prefix + "up_exps.weight", 23, 136L << 20, 2048, 512, 256);
                TensorCheck(prefix + "down_exps.weight", 12, 144L << 20, 512, 2048, 256);
            }
        }
        internal void CheckPle() {
            TensorCheck("per_layer_token_embd.weight", 20, 11520258048L, 128, 160003584);
        }
    }

    internal sealed class Model {
        public string Pack, Trunk, Ple, Profile;
        public Tokenizer Codec;
        static bool Has(string path, string part) {
            return Path.GetFileName(path).IndexOf(part, StringComparison.OrdinalIgnoreCase) >= 0;
        }
        static string Find(IEnumerable<string> items, string label) {
            string[] matches = items.OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToArray();
            if (matches.Length == 0) throw new FileNotFoundException(label + " 파일을 찾지 못했습니다.");
            if (matches.Length > 1) throw new InvalidDataException(label + " 경로가 여러 개입니다.");
            return matches[0];
        }
        static void CheckProfile(string path) {
            using (var r = new BinaryReader(File.OpenRead(path))) {
                if (r.BaseStream.Length != 81944 || r.ReadUInt32() != 0x50525453 ||
                    r.ReadInt32() != 1 || r.ReadInt32() != 40 || r.ReadInt32() != 256)
                    throw new InvalidDataException("STRP 40 × 256 프로필이 필요합니다.");
            }
        }
        internal static Model Open(string root) {
            var m = new Model();
            string models = Path.Combine(root, "models"), packs = Path.Combine(root, "packs");
            if (!Directory.Exists(models) || !Directory.Exists(packs))
                throw new DirectoryNotFoundException("models와 packs가 들어 있는 Strata 폴더를 선택하세요.");
            var folders = Directory.GetDirectories(models).Where(x => Has(x, "qwen4") && Has(x, "35b"));
            m.Trunk = Find(folders.SelectMany(x => Directory.GetFiles(x, "*.gguf"))
                .Where(x => Has(x, "trunk") && (Has(x, "iq4") || !Has(x, "ud-"))), "IQ4_XS trunk");
            string dir = Path.GetDirectoryName(m.Trunk);
            string[] ggufs = Directory.GetFiles(dir, "*.gguf");
            var sh2 = ggufs.Where(x => Has(x, "00002-of-00002") || Has(x, "ple-q4"));
            var iq = sh2.Where(x => Has(x, "iq4"));
            m.Ple = Find(iq.Any() ? iq : sh2, "PLE");
            m.Profile = Find(Directory.GetFiles(dir, "*.bin").Where(x => Has(x, "profile") && Has(x, "40x256")), "STRP");
            m.Pack = Find(Directory.GetDirectories(packs).Where(x => Has(x, "qwen4") && Has(x, "iq4")
                && File.Exists(Path.Combine(x, "index.txt")) && File.Exists(Path.Combine(x, "native_experts.txt"))
                && File.Exists(Path.Combine(x, "dense.bin"))), "IQ4_XS pack");
            CheckProfile(m.Profile);
            var trunk = new Header(m.Trunk);
            trunk.CheckTrunk();
            new Header(m.Ple).CheckPle();
            if (!trunk.IsQwenTokenizer) {
                string first = Find(ggufs.Where(x => Has(x, "00001-of-00002") && Has(x, "iq4")), "IQ4_XS shard 1");
                trunk = new Header(first);
            }
            m.Codec = new Tokenizer(trunk);
            return m;
        }
    }
}
