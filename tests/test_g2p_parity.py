"""Verify 100% exact token-ID parity between python/g2p_vi.py and csrc/g2p_vi.c."""

from __future__ import annotations

import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from g2p_vi_v5 import text_to_ids_v5  # noqa: E402
from g2p_vi_v6 import text_to_ids_v6, text_to_ids_v7  # noqa: E402

TEST_CASES = [
    "Xin chào Việt Nam!",
    "Hôm nay là ngày 8 tháng 12 năm 2026.",
    "Nguyễn Hoàng Quân đi học Toán ở Hà Nội.",
    "Giá 250000đ giảm 25,5%, giếng nước quê tôi thật mát.",
    "Gì thế này? Gìn giữ bản sắc văn hóa dân tộc.",
    "Nghĩ ngợi, nghiêng ngả, khuỷu tay, ngoằn ngoèo, khuya rồi.",
    "Hoà bình và hòa bình, thuở xưa, huơ tay, tuyển sinh, luật pháp.",
    "Quốc gia, quý giá, quên mất, quả cam, quân đội.",
    "Mưa rơi, mùa thu, muốn đi, mười lăm, người yêu, rượu ngon.",
    "Số 0, 1, 5, 10, 15, 21, 24, 25, 101, 105, 115, 1005, 1000000, 1234567890.",
    "3.14 và 99,99% với 50đ một cái.",
    "CPU, GPU, WASM và AI chạy offline 100% trên C99.",
    "Đường đi khó, không khó vì ngăn sông cách núi; mà khó vì lòng người ngại núi e sông!",
    "   Nhiều   khoảng   trắng,   dấu   câu...   và \"ngoặc kép\" (ngoặc đơn) — gạch ngang!  ",
    # NFD decomposed Vietnamese input (macOS style)
    unicodedata.normalize("NFD", "Tiếng Việt chuẩn hóa NFD: Nguyễn Ánh Tuyết, ươm mầm, khẳng định!"),
    unicodedata.normalize("NFD", "Ăn ổi ở Đà Nẵng, uống rượu ướp lạnh, hỡi người ơi!"),
    # All 6 tones on all 12 vowels
    "ma mà mả mã má mạ",
    "bă bằ bẳ bẵ bắ bặ",
    "câ cầ cẩ cẫ cấ cậ",
    "me mè mẻ mẽ mé mẹ",
    "bê bề bể bễ bế bệ",
    "mi mì mỉ mĩ mí mị",
    "mo mò mỏ mõ mó mọ",
    "cô cồ cổ cỗ cố cộ",
    "mơ mờ mở mỡ mớ mợ",
    "mu mù mủ mũ mú mụ",
    "tư từ tử tữ tứ tự",
    "ky kỳ kỷ kỹ ký kỵ",
    # Rounded nuclei stress cases for v6
    "Trí tuệ nhân tạo chạy thuần bằng ngôn ngữ lập trình, không cần thư viện ngoài, nghe tự nhiên như người thật.",
    "Quốc gia, quyền lợi, quy định, quý báu, quá đẹp, quả cam, quân đội, quê hương, quen thuộc, quơ tay.",
    "Khỏe mạnh, ngoằn ngoèo, khuỷu tay, chuyện kể, khuyên nhủ, tuyển sinh, thuyền trưởng, thuở xưa.",
    # Edge cases: empty / punctuation only
    "",
    "...",
    ",,,",
]


def check_version(bin_path: Path, ver: str, py_fn, cli_args: list[str]) -> None:
    inp = "\n".join(TEST_CASES) + "\n"
    proc = subprocess.run(
        [str(bin_path), *cli_args],
        input=inp.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    c_lines = proc.stdout.decode("utf-8").splitlines()
    assert len(c_lines) == len(TEST_CASES), f"{ver} line count mismatch: {len(c_lines)} vs {len(TEST_CASES)}"

    mismatches = 0
    for idx, (text, c_line) in enumerate(zip(TEST_CASES, c_lines)):
        py_ids = py_fn(text, add_blank=True)
        c_ids = [int(x) for x in c_line.split()] if c_line.strip() else []
        if py_ids != c_ids:
            mismatches += 1
            print(f"[FAIL {ver}] Case {idx}: {text!r}")
            print(f"  PY ({len(py_ids)}): {py_ids[:30]}")
            print(f"  C  ({len(c_ids)}): {c_ids[:30]}")

    if mismatches > 0:
        sys.exit(f"G2P {ver} parity FAILED with {mismatches} mismatches!")
    print(f"[PASS] G2P {ver} 100% exact parity across {len(TEST_CASES)} test cases!")


def main() -> None:
    bin_path = ROOT / "build" / "test_g2p_cli"
    check_version(bin_path, "v5", text_to_ids_v5, [])
    check_version(bin_path, "v6", text_to_ids_v6, ["--v6"])
    check_version(bin_path, "v7", text_to_ids_v7, ["--v7"])


if __name__ == "__main__":
    main()
