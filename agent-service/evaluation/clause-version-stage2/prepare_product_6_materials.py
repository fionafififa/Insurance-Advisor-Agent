"""Prepare the full-text Markdown and isolated synthetic V2 for product 6."""

import copy
import hashlib
import json
import re
from pathlib import Path

from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.generic import ByteStringObject, ContentStream, DecodedStreamObject, DictionaryObject, NameObject


APP_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = APP_ROOT.parent
DATA = APP_ROOT / "data" / "clause-version-stage2"
STAGE0 = APP_ROOT / "evaluation" / "clause-version-stage0" / "product-6-cases.json"
EVIDENCE = Path(__file__).resolve().parent
V1_MARKDOWN = DATA / "product-6-v1.md"
V2_PDF = DATA / "product-6-v2-test.pdf"
V2_MARKDOWN = DATA / "product-6-v2-test.md"
PDF_TEST_LABEL = "SYNTHETIC V2 / TEST USE ONLY / NOT AN INSURANCE POLICY"
MARKDOWN_TEST_LABEL = "> 合成测试材料 V2，仅用于隔离环境演练，禁止用于保险咨询。"
ORIGINAL_PERIOD = "自本合同生效之日零时起 15 日（含第 15 日）为犹豫期"
TEST_PERIOD = "自本合同生效之日零时起 20 日（含第 20 日）为犹豫期"
PART_NUMBERS = "一二三四五六七八九十百"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def path_from_workspace(path: Path) -> str:
    return path.relative_to(WORKSPACE).as_posix()


def strip_whitespace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def replace_cooling_period_glyphs(page: PageObject, writer: PdfWriter) -> None:
    # These two text runs and glyph IDs are tied to the Stage 0 PDF hash.
    source_runs = {301.32: ["0014", "0018"], 357.959: ["0014", "0018"]}
    replacement = ["0015", "0013"]
    stream = ContentStream(page.get_contents(), writer)
    x = y = None
    for operands, operator in stream.operations:
        if operator == b"Tm":
            x, y = map(float, operands[4:6])
        elif operator == b"Tj" and y == 348.05 and x in source_runs:
            index = len(replacement) - len(source_runs[x])
            glyphs = getattr(operands[0], "original_bytes", operands[0])
            if not isinstance(glyphs, bytes) or glyphs.hex() != source_runs[x].pop(0):
                raise ValueError("Unexpected cooling-period glyphs in the source PDF")
            operands[0] = ByteStringObject(bytes.fromhex(replacement[index]))
    if any(source_runs.values()):
        raise ValueError("Both original cooling-period values are required")
    page.replace_contents(stream)


def test_banner(page: PageObject) -> PageObject:
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    overlay = PageObject.create_blank_page(width=width, height=height)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica-Bold"),
    })
    overlay[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/Stage2Banner"): font}),
    })
    stream = DecodedStreamObject()
    stream.set_data((
        f"q\n0.56 0.12 0.13 rg\n90 {height - 52:.3f} {width - 180:.3f} 23 re f\n"
        f"1 1 1 rg\nBT /Stage2Banner 9 Tf 104 {height - 44:.3f} Td ({PDF_TEST_LABEL}) Tj ET\nQ\n"
    ).encode("ascii"))
    overlay[NameObject("/Contents")] = stream
    return overlay


def create_synthetic_pdf(source: PdfReader) -> list[str]:
    writer = PdfWriter(clone_from=source)
    replace_cooling_period_glyphs(writer.pages[11], writer)
    for page in writer.pages:
        page.merge_page(test_banner(page))
    writer.add_metadata({
        "/Title": "合成测试材料 V2 · 禁止对客使用",
        "/Subject": PDF_TEST_LABEL,
    })
    writer.write(V2_PDF)
    result = [page.extract_text() for page in PdfReader(V2_PDF).pages]
    originals = [page.extract_text() for page in source.pages]
    if len(result) != len(originals):
        raise ValueError("Synthetic PDF must preserve the original page count")
    for index, (before, after) in enumerate(zip(originals, result)):
        if after.count(PDF_TEST_LABEL) != 1:
            raise ValueError(f"Missing synthetic banner on page {index + 1}")
        expected = before.replace(ORIGINAL_PERIOD, TEST_PERIOD, 1) if index == 11 else before
        if strip_whitespace(after.replace(PDF_TEST_LABEL, "")) != strip_whitespace(expected):
            raise ValueError(f"Unexpected text change on page {index + 1}")
    return originals


def markdown_from_pdf(pages: list[str]) -> str:
    output = []
    part = article = ""
    for number, page in enumerate(pages, start=1):
        lines = page.splitlines()
        if not lines or lines[0].strip() != str(number):
            raise ValueError(f"Unexpected leading page number on page {number}")
        for line in (line.strip() for line in lines[1:] if line.strip()):
            level = 0
            if re.match(rf"^第[{PART_NUMBERS}]+部分\s+\S", line):
                part = line
                level = 1
            elif re.match(rf"^第[{PART_NUMBERS}]+条\s+\S", line):
                article = line.split()[0]
                level = 2
            elif part == "第七部分 释义" and re.match(rf"^[{PART_NUMBERS}]+、[^，。；]{{1,55}}$", line):
                level = 2
            elif re.match(rf"^（[{PART_NUMBERS}]+）", line) and (
                article == "第七条" or (article == "第六条" and line.endswith(("（必选）", "（可选）")))
            ):
                level = 3
            if level:
                output.extend(("", f"{'#' * level} {line}", ""))
            else:
                output.append(line)
    return "\n".join(output).strip() + "\n"


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate_evidence(fixture: dict, pages: list[str], markdown: str) -> None:
    normalized_markdown = strip_whitespace(markdown)
    for case in fixture["cases"]:
        for evidence in case["evidence"]:
            normalized_page = strip_whitespace(pages[evidence["page"] - 1])
            if not any(all(strip_whitespace(phrase) in normalized_page and strip_whitespace(phrase) in normalized_markdown
                           for phrase in group) for group in evidence["matches"]):
                raise ValueError(f"Source evidence differs for {evidence['id']}")


def main() -> None:
    fixture = json.loads(STAGE0.read_text(encoding="utf-8"))
    v1_pdf = WORKSPACE / fixture["provenance"]["pdf"]
    source_hash = sha256(v1_pdf)
    if source_hash != fixture["provenance"]["pdf_sha256"]:
        raise ValueError("Original PDF differs from the Stage 0 material")
    DATA.mkdir(parents=True, exist_ok=True)
    pages = create_synthetic_pdf(PdfReader(v1_pdf))
    markdown = markdown_from_pdf(pages)
    if markdown.count(ORIGINAL_PERIOD) != 1:
        raise ValueError("Expected a single cooling-period sentence in the original")
    v2_markdown = MARKDOWN_TEST_LABEL + "\n\n" + markdown.replace(ORIGINAL_PERIOD, TEST_PERIOD, 1)
    V1_MARKDOWN.write_text(markdown, encoding="utf-8", newline="\n")
    V2_MARKDOWN.write_text(v2_markdown, encoding="utf-8", newline="\n")

    v2_fixture = copy.deepcopy(fixture)
    v2_fixture["provenance"].update({
        "pdf": path_from_workspace(V2_PDF),
        "pdf_title": "合成测试材料 V2 · 禁止对客使用",
        "pdf_sha256": sha256(V2_PDF),
        "synthetic_test_only": True,
        "synthetic_source_pdf_sha256": source_hash,
    })
    changed_case = next(case for case in v2_fixture["cases"] if case["id"] == "P6-03")
    changed_case["reference_answer"] = changed_case["reference_answer"].replace("15 日", "20 日")
    changed_sentence = changed_case["evidence"][0]["matches"][0][0]
    changed_case["evidence"][0]["matches"][0][0] = changed_sentence.replace("15日", "20日")
    v2_pages = [page.extract_text() for page in PdfReader(V2_PDF).pages]
    validate_evidence(fixture, pages, markdown)
    validate_evidence(v2_fixture, v2_pages, v2_markdown)
    write_json(EVIDENCE / "product-6-v2-test-cases.json", v2_fixture)
    write_json(EVIDENCE / "product-6-material-review.json", {
        "product_id": 6,
        "pdf_pages": len(pages),
        "v1": {"pdf": path_from_workspace(v1_pdf), "pdf_sha256": source_hash,
               "markdown": path_from_workspace(V1_MARKDOWN), "markdown_sha256": sha256(V1_MARKDOWN)},
        "v2": {"pdf": path_from_workspace(V2_PDF), "pdf_sha256": sha256(V2_PDF),
               "markdown": path_from_workspace(V2_MARKDOWN), "markdown_sha256": sha256(V2_MARKDOWN),
               "synthetic_test_only": True, "banner_pages": len(v2_pages)},
        "markdown_preparation": "从文本型 PDF 按页提取全文，去掉页码并按部分、条、释义和明确的小节标记 Markdown 标题，沿用原始正文顺序和换行。",
        "body_diff": {"pdf_page": 12, "section": "第八条 犹豫期", "changed_number_occurrences": 2,
                      "original": ORIGINAL_PERIOD, "synthetic": TEST_PERIOD},
        "review": [
            {"case_id": "P6-01", "pages": [15], "section": "第十条 保险期间与不保证续保", "verdict": "两版原文一致"},
            {"case_id": "P6-02", "pages": [11, 12], "section": "第七条（三）免赔额", "verdict": "两版分别保留个人账户可抵扣和统筹账户不可抵扣"},
            {"case_id": "P6-03", "pages": [12], "section": "第八条 犹豫期", "verdict": "V1 两处为 15 日，合成 V2 两处为 20 日，解除合同和无息退费原文一致"},
        ],
    })


if __name__ == "__main__":
    main()
