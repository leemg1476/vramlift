// SPDX-License-Identifier: MIT
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace VRAMLift {
    // Qwen4 uses the Qwen3.5 split rule and ignore_merges. Keep control
    // tokens outside the user's byte-BPE text.
    internal sealed class Tokenizer {
        static readonly Regex Pieces = new Regex(
            @"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])" +
            @"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*" +
            @"|\s*[\r\n]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant);
        readonly string[] vocab;
        readonly Dictionary<string, int> ids = new Dictionary<string, int>(248044, StringComparer.Ordinal);
        readonly Dictionary<string, int> ranks = new Dictionary<string, int>(250000, StringComparer.Ordinal);
        readonly char[] bytes = new char[256];
        readonly Dictionary<char, byte> reverse = new Dictionary<char, byte>();
        internal Tokenizer(Header header) {
            if (!header.IsQwenTokenizer) throw new InvalidDataException("Qwen4 토크나이저가 필요합니다.");
            vocab = header.Tokens;
            if (vocab[248044] != "<|endoftext|>" || vocab[248045] != "<|im_start|>" ||
                vocab[248046] != "<|im_end|>" || vocab[248068] != "<think>" || vocab[248069] != "</think>")
                throw new InvalidDataException("Qwen4 special token mismatch");
            for (int i = 0; i < 248044; i++) ids.Add(vocab[i], i);
            for (int i = 0; i < header.Merges.Length; i++) ranks.Add(header.Merges[i], i);
            int extra = 256;
            for (int i = 0; i < 256; i++) {
                bytes[i] = (char)(((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174) ? i : extra++);
                reverse.Add(bytes[i], (byte)i);
            }
        }
        static IEnumerable<string> Split(string text) {
            // The Framework regex engine sees UTF-16 units. Represent a pair
            // by a single scalar of the same class, retaining its source span.
            int[] offset = new int[text.Length + 1];
            var categories = new StringBuilder(text.Length);
            for (int i = 0; i < text.Length; i++) {
                offset[categories.Length] = i;
                if (Char.IsSurrogatePair(text, i)) {
                    var c = CharUnicodeInfo.GetUnicodeCategory(text, i);
                    categories.Append(Char.IsLetter(text, i) ? 'x' : Char.IsNumber(text, i) ? '0' :
                        c == UnicodeCategory.NonSpacingMark || c == UnicodeCategory.SpacingCombiningMark ||
                        c == UnicodeCategory.EnclosingMark ? '\u0300' : '!');
                    i++;
                } else categories.Append(text[i]);
            }
            offset[categories.Length] = text.Length;
            foreach (Match m in Pieces.Matches(categories.ToString()))
                yield return text.Substring(offset[m.Index], offset[m.Index + m.Length] - offset[m.Index]);
        }
        void AddText(List<int> output, string text) {
            foreach (string piece in Split(text)) {
                string word = new string(Encoding.UTF8.GetBytes(piece).Select(b => bytes[b]).ToArray());
                int id;
                if (ids.TryGetValue(word, out id)) { output.Add(id); continue; }
                if (word.Length > 4096) throw new ArgumentException("너무 긴 단어를 공백으로 나눠주세요.");
                var parts = word.Select(c => c.ToString()).ToList();
                while (parts.Count > 1) {
                    int best = Int32.MaxValue, at = -1, rank;
                    for (int j = 0; j + 1 < parts.Count; j++) {
                        if (ranks.TryGetValue(parts[j] + " " + parts[j + 1], out rank) && rank < best) {
                            best = rank;
                            at = j;
                        }
                    }
                    if (at < 0) break;
                    parts[at] += parts[at + 1];
                    parts.RemoveAt(at + 1);
                }
                foreach (string part in parts) output.Add(ids[part]);
            }
        }
        internal int[] Chat(string prompt) {
            if (String.IsNullOrWhiteSpace(prompt)) throw new ArgumentException("질문을 입력하세요.");
            var result = new List<int> { 248045 };
            AddText(result, "system\nReasoning effort is set to off.");
            result.Add(248046);
            AddText(result, "\n");
            result.Add(248045);
            AddText(result, "user\n" + prompt.Trim().Replace("\r\n", "\n"));
            result.Add(248046);
            AddText(result, "\n");
            result.Add(248045);
            AddText(result, "assistant\n");
            result.Add(248068);
            result.Add(248069);
            return result.ToArray();
        }
        internal string Decode(IEnumerable<int> tokens) {
            var decoded = new List<byte>();
            foreach (int id in tokens) {
                if (id < 0 || id >= vocab.Length) throw new InvalidDataException("Invalid generated token");
                if (id == 248044 || id == 248046) break;
                if (id >= 248044) { decoded.AddRange(Encoding.UTF8.GetBytes(vocab[id])); continue; }
                foreach (char c in vocab[id]) decoded.Add(reverse[c]);
            }
            return Encoding.UTF8.GetString(decoded.ToArray());
        }
    }
}
