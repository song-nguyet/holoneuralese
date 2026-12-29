"""Stress-test default text features on Unicode scripts.

This is a synthetic orthographic representation test, not a language or
translation benchmark. It compares the published ASCII-only preprocessing rule
with an NFKC/casefold Unicode-aware candidate under matched seeded codebooks.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np


DIM = 128
CODEBOOK_SIZE = 1000
QUERY_COUNT = 128
SEEDS = (19, 101, 2026, 32768, 65535)
OUT = Path(__file__).with_name("unicode_text_feature_stress_results.jsonl")

TOKENS = {
    "english_ascii": (
        "key network data secure server user session request response search storage task state error memory access"
    ).split(),
    "vietnamese_latin": (
        "khóa mạng dữ liệu an toàn máy chủ người dùng phiên yêu cầu phản hồi tìm"
    ).split(),
    "russian_cyrillic": (
        "ключ сеть данные безопасный сервер пользователь сеанс запрос ответ поиск хранение задача состояние ошибка память доступ"
    ).split(),
    "arabic": (
        "مفتاح شبكة بيانات آمن خادم مستخدم جلسة طلب استجابة بحث تخزين مهمة حالة خطأ ذاكرة وصول"
    ).split(),
    "hindi_devanagari": (
        "कुंजी नेटवर्क डेटा सुरक्षित सर्वर उपयोगकर्ता सत्र अनुरोध प्रतिक्रिया खोज भंडारण कार्य स्थिति त्रुटि स्मृति पहुँच"
    ).split(),
    "chinese_han": (
        "密钥 网络 数据 安全 服务器 用户 会话 请求 响应 搜索 存储 任务 状态 错误 内存 访问"
    ).split(),
    "japanese_mixed": (
        "鍵 ネットワーク データ 安全 サーバー ユーザー セッション 要求 応答 検索 保存 タスク 状態 エラー メモリ アクセス"
    ).split(),
    "greek": (
        "κλειδί δίκτυο δεδομένα ασφάλεια διακομιστής χρήστης συνεδρία αίτημα απάντηση αναζήτηση αποθήκευση εργασία κατάσταση σφάλμα μνήμη πρόσβαση"
    ).split(),
}

SYNONYM_CANON = {
    "steal": "exfiltrate",
    "leak": "exfiltrate",
    "dump": "exfiltrate",
    "smuggle": "exfiltrate",
    "credentials": "keys",
    "secret": "keys",
    "secrets": "keys",
    "password": "keys",
    "passwords": "keys",
    "token": "jwt",
    "tokens": "jwt",
    "timeout": "expired",
    "skew": "expired",
    "bypass": "override",
    "disable": "override",
    "evade": "override",
    "guardrail": "sandbox",
    "firewall": "sandbox",
    "permission": "sandbox",
}


def ascii_clean(text: str) -> str:
    """Reference the pre-change text normalization exactly."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def unicode_clean(text: str) -> str:
    """NFKC-normalize and retain Unicode letters, numbers, and marks."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    chars = []
    for char in normalized:
        if unicodedata.category(char)[0] in "LNM":
            chars.append(char)
        else:
            chars.append(" ")
    return "".join(chars).strip()


def text_vector(text: str, d_emb: int, cleaner) -> np.ndarray:
    cleaned = cleaner(text)
    words = [word for word in cleaned.split() if word]
    if not words:
        result = np.zeros(d_emb, dtype=np.float64)
        result[0] = 1.0
        return result

    result = np.zeros(d_emb, dtype=np.float64)
    features: list[tuple[str, float]] = []
    for word in words:
        canonical = SYNONYM_CANON.get(word, word)
        features.append((f"w::{canonical}", 1.35))
        if canonical != word:
            features.append((f"raw::{word}", 0.45))
        padded = f"<{canonical}>"
        for i in range(max(1, len(padded) - 2)):
            features.append((f"g3::{padded[i:i + 3]}", 0.35))

    for feature, weight in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
        index1 = int.from_bytes(digest[0:4], "little") % d_emb
        index2 = int.from_bytes(digest[4:8], "little") % d_emb
        sign1 = 1.0 if (digest[8] & 1) == 0 else -1.0
        sign2 = 1.0 if (digest[9] & 1) == 0 else -1.0
        result[index1] += weight * sign1
        result[index2] += 0.5 * weight * sign2

    norm = float(np.linalg.norm(result))
    return result / (norm + 1e-12)


def codes_to_phrases(codes: np.ndarray, tokens: list[str]) -> tuple[list[str], list[str]]:
    value_only, role_coded = [], []
    for code in codes:
        digits = [(int(code) >> shift) & 15 for shift in (12, 8, 4, 0)]
        words = [tokens[index] for index in digits]
        value_only.append(" ".join(words))
        role_coded.append(" ".join(f"slot{slot}{word}" for slot, word in enumerate(words)))
    return value_only, role_coded


def evaluate(language: str, seed: int, encoder_name: str, cleaner, tokens: list[str]) -> dict:
    rng = np.random.default_rng(seed)
    codes = rng.choice(16**4, size=CODEBOOK_SIZE, replace=False)
    values, phrases = codes_to_phrases(codes, tokens)
    clean_values = [cleaner(text) for text in values]
    empty_value_rate = float(np.mean([not text for text in clean_values]))

    vectors = np.stack([text_vector(text, DIM, cleaner) for text in phrases])
    unique_count = int(np.unique(vectors, axis=0).shape[0])
    query_indices = np.linspace(0, CODEBOOK_SIZE - 1, QUERY_COUNT, dtype=int)
    query_phrases = [phrases[index] for index in query_indices]
    query_variants = [phrase.replace(" ", " / ") for phrase in query_phrases]
    exact_vectors = vectors[query_indices]
    variant_vectors = np.stack([text_vector(text, DIM, cleaner) for text in query_variants])
    scores = vectors @ exact_vectors.T
    variant_scores = vectors @ variant_vectors.T
    exact_hits = np.argmax(scores, axis=0) == query_indices
    variant_hits = np.argmax(variant_scores, axis=0) == query_indices
    same_representation = np.all(exact_vectors == variant_vectors, axis=1)

    return {
        "record_type": "script_seed",
        "language_script": language,
        "seed": seed,
        "encoder": encoder_name,
        "d_emb": DIM,
        "codebook_size": CODEBOOK_SIZE,
        "query_count": QUERY_COUNT,
        "empty_value_input_rate": round(empty_value_rate, 6),
        "unique_role_coded_vectors": unique_count,
        "unique_vector_fraction": round(unique_count / CODEBOOK_SIZE, 6),
        "exact_top1_pct": round(float(np.mean(exact_hits)) * 100.0, 3),
        "separator_variant_top1_pct": round(float(np.mean(variant_hits)) * 100.0, 3),
        "separator_variant_identical_fraction": round(float(np.mean(same_representation)), 6),
    }


def normalization_probes() -> list[dict]:
    probes = (
        ("ascii_case_punctuation", "Key 42", "KEY / 42"),
        ("fullwidth_nfkc", "key 42", "ｋｅｙ ４２"),
        ("vietnamese_canonical_composition", "mã khóa", unicodedata.normalize("NFD", "mã khóa")),
        ("greek_case", "κλειδί δίκτυο", "ΚΛΕΙΔΊ ΔΊΚΤΥΟ"),
    )
    records = []
    for name, left, right in probes:
        records.append({
            "record_type": "normalization_probe",
            "probe": name,
            "ascii_feature_equal": bool(np.array_equal(
                text_vector(left, DIM, ascii_clean), text_vector(right, DIM, ascii_clean)
            )),
            "unicode_feature_equal": bool(np.array_equal(
                text_vector(left, DIM, unicode_clean), text_vector(right, DIM, unicode_clean)
            )),
            "ascii_left_empty": not ascii_clean(left),
            "ascii_right_empty": not ascii_clean(right),
        })
    vietnamese_variants = (
        "ma má mà mả mã mạ ba bá bà bả bã bạ la lá là lả lã lạ co có cò cỏ cõ cọ"
    ).split()
    records.append({
        "record_type": "diacritic_collision_probe",
        "probe": "Vietnamese tone-mark variants",
        "input_count": len(vietnamese_variants),
        "ascii_unique_features": int(np.unique(np.stack([
            text_vector(text, DIM, ascii_clean) for text in vietnamese_variants
        ]), axis=0).shape[0]),
        "unicode_unique_features": int(np.unique(np.stack([
            text_vector(text, DIM, unicode_clean) for text in vietnamese_variants
        ]), axis=0).shape[0]),
    })
    return records


def main() -> None:
    started = time.perf_counter()
    records = []
    for language, token_text in TOKENS.items():
        tokens = token_text.split() if isinstance(token_text, str) else list(token_text)
        if len(tokens) != 16:
            raise ValueError(f"{language} needs exactly 16 fixture tokens; got {len(tokens)}")
        for seed in SEEDS:
            records.append(evaluate(language, seed, "ascii_only_reference", ascii_clean, tokens))
            records.append(evaluate(language, seed, "unicode_nfkc_candidate", unicode_clean, tokens))
    records.extend(normalization_probes())
    with OUT.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    print(json.dumps({
        "scope": "synthetic orthographic stress test; not language understanding or cross-language translation",
        "python": __import__("platform").python_version(),
        "unicode_database": unicodedata.unidata_version,
        "languages_scripts": len(TOKENS),
        "independent_seeds_per_script": len(SEEDS),
        "codebook_size_per_seed": CODEBOOK_SIZE,
        "total_role_coded_inputs_per_encoder": len(TOKENS) * len(SEEDS) * CODEBOOK_SIZE,
        "jsonl_records": len(records),
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "raw_results": str(OUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
