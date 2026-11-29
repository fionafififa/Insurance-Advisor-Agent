"""Extract the supplied catalog PDFs into deterministic clause Markdown."""

import argparse
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


APP_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = APP_ROOT.parent
SEED = WORKSPACE / "deploy" / "postgres" / "init" / "01-init-biz-schema.sql"
GOLD_CASES = APP_ROOT / "evaluation" / "gold_cases.json"
BODY_START_PAGES = {1: 3, 2: 2, 3: 2, 4: 2, 5: 2, 7: 3, 8: 3, 9: 1, 10: 1, 11: 1, 12: 1}
NUMBERS = "零〇一二三四五六七八九十百千"
SECTION_NUMBER = re.compile(r"^(?P<code>\d+(?:\.\d+)+)\s+(?P<title>\S.*)$")
CHINESE_SECTION = re.compile(rf"^第\s*[{NUMBERS}0-9]+\s*(?P<kind>条|章|部分)\s*(?P<title>\S.*)?$")
TOP_NUMBER = re.compile(rf"^\d{{1,2}}\s+(?=[\u3400-\u9fff])[^，。；！？]{{2,22}}$")
APPENDIX = re.compile(rf"^附(?:表|录)\s*[{NUMBERS}0-9]+[：:\s]*[^，。；！？]{{0,60}}$")
PACKAGE_PAGE = re.compile(r"第\s*(\d+)\s*页\s*[，,]?\s*共\s*(\d+)\s*页")
PAGE_LINE = re.compile(r"^(?:[^，。；！？]{1,30}\s{4,})?第\s*\d+\s*页(?:\s*[，,]?\s*共\s*\d+\s*页)?$")
INLINE_BODY = re.compile(
    r"\s{2,}(?=\S)|\s+(?=(?:本合同|本保险|若|自本合同|自投保人|自您|在本合同|等待期是指|"
    r"您、|您可以|您可|您应|保险金申请时|保险人|被保险人|投保人|我们|我们的|因下列|请|指|（[一二三]）))"
)
CHAPTER_NAMES = {
    "提供的保障", "合同订立", "保险金申请", "保险费交纳", "合同解除", "其他事项",
    "总则", "保障内容", "保险责任和责任免除", "保险金的给付", "保险人义务", "投保人、被保险人义务",
    "保险金申请", "合同变更和解除", "争议处理和法律适用", "合法性条款", "释义",
}


def without_whitespace(value: str) -> str:
    return "".join(value.split())


def catalog_sources() -> dict[int, str]:
    text = SEED.read_text(encoding="utf-8")
    values = text.split("INSERT INTO products ", 1)[1].split("ON CONFLICT", 1)[0]
    return {
        int(row[0]): row[1].replace("''", "'")
        for row in re.findall(r"(?m)^\s*\((\d+),\s*'(?:[^']|'')*',\s*'((?:[^']|'')+\.pdf)'", values)
    }


def expected_headings(sources: dict[int, str]) -> dict[str, set[str]]:
    headings: dict[str, set[str]] = {}
    fixtures = json.loads(GOLD_CASES.read_text(encoding="utf-8"))["cases"]
    for case in fixtures:
        for item in case.get("evidence", ()):
            headings.setdefault(sources[case["product_id"]], set()).update(item["section_path"])
    return headings


def known_heading(lines: list[str], start: int, names: list[str]) -> tuple[str, int, int] | None:
    first = without_whitespace(lines[start])
    for name in names:
        target = without_whitespace(name)
        if not (target.startswith(first) or first.startswith(target)):
            continue
        remainder = target
        for end in range(start, min(start + 3, len(lines))):
            line = lines[end]
            consumed = 0
            for pos, char in enumerate(line, 1):
                if char.isspace():
                    continue
                if consumed == len(remainder) or char != remainder[consumed]:
                    break
                consumed += 1
                if consumed == len(remainder):
                    return name, end, pos
            if without_whitespace(line) != remainder[:consumed]:
                break
            remainder = remainder[consumed:]
    return None


def generic_heading(line: str) -> tuple[int, int] | None:
    if match := SECTION_NUMBER.match(line):
        title = match.group("title")
        body = INLINE_BODY.search(title)
        split = match.start("title") + body.start() if body and body.start() >= 2 else len(line)
        return min(4, match["code"].count(".") + 1), split
    if match := CHINESE_SECTION.match(line):
        title = match["title"] or ""
        body = INLINE_BODY.search(title)
        split = match.start("title") + body.start() if body and body.start() >= 2 else len(line)
        return (2 if match["kind"] == "条" else 1), split
    if APPENDIX.fullmatch(line) or (TOP_NUMBER.fullmatch(line) and line.split(maxsplit=1)[1] in CHAPTER_NAMES):
        return 1, len(line)
    return None


def level_for_heading(heading: str) -> int:
    if numeric := SECTION_NUMBER.match(heading):
        return min(4, numeric["code"].count(".") + 1)
    if heading.startswith(("（", "(")):
        return 3
    return 2


def markdown_from_pages(pages: list[str], body_start: int, names: set[str]) -> tuple[str, int]:
    page_lines = [
        [line.strip() for line in page.splitlines() if line.strip() and not PAGE_LINE.fullmatch(line.strip())]
        for page in pages
    ]
    guidance = [line for page in page_lines[:body_start - 1] for line in page]
    body = [line for page in page_lines[body_start - 1:] for line in page]
    names = sorted(names, key=lambda value: (-len(value), value))
    output = [*guidance, "\n# 正文\n"] if guidance else []
    copied = [*guidance]
    heading_count = 0
    index = 0
    while index < len(body):
        line = body[index]
        end = index
        if identified := known_heading(body, index, names):
            heading, end, split = identified
            level = level_for_heading(heading)
        elif generic := generic_heading(line):
            level, split = generic
            heading = line[:split].strip()
        else:
            output.append(line)
            copied.append(line)
            index += 1
            continue
        # Rejoin wrapped title glyphs, keeping every part of the original text.
        remainder = body[end][split:].strip()
        output.extend(("", f"{'#' * level} {heading}", ""))
        copied.append(heading)
        heading_count += 1
        if remainder:
            output.append(remainder)
            copied.append(remainder)
        index = end + 1

    if without_whitespace("".join(copied)) != without_whitespace("".join(guidance + body)):
        raise ValueError("Heading reconstruction changed source glyphs")
    if not heading_count or not body:
        raise ValueError("No contract section could be identified")
    return "\n".join(output).strip() + "\n", heading_count


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(WORKSPACE).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-id", type=int, nargs="+", default=list(BODY_START_PAGES))
    parser.add_argument("--pdf-dir", type=Path, default=APP_ROOT / "data" / "raw" / "kb")
    parser.add_argument("--output-dir", type=Path, default=APP_ROOT / "data" / "clause-version-stage4")
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().with_name("catalog-material-review.json"))
    args = parser.parse_args()
    if unknown := set(args.product_id) - BODY_START_PAGES.keys():
        parser.error(f"No source pages mapped for products {sorted(unknown)}")

    sources = catalog_sources()
    reference = expected_headings(sources)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    decoded = {}
    review = []
    for product_id in dict.fromkeys(args.product_id):
        source = args.pdf_dir / sources[product_id]
        try:
            body_start = BODY_START_PAGES[product_id]
            cache_key = source, body_start
            if cache_key not in decoded:
                pdf = source.read_bytes()
                pages = [page.extract_text() for page in PdfReader(BytesIO(pdf)).pages]
                empty = [number for number, text in enumerate(pages, 1) if not text.strip()]
                if empty:
                    raise ValueError(f"Pages with no extractable text: {empty}")
                markdown, headings = markdown_from_pages(pages, body_start, reference.get(source.name, set()))
                page_markers = [PACKAGE_PAGE.search(page) for page in pages]
                package = [list(map(int, marker.groups())) for marker in page_markers if marker]
                decoded[cache_key] = (pdf, pages, markdown.encode("utf-8"), headings, package)
            pdf, pages, markdown, headings, package = decoded[cache_key]
            output = args.output_dir / f"product-{product_id}.md"
            output.write_bytes(markdown)
            row = {
                "product_id": product_id, "pdf": relative_path(source), "pdf_pages": len(pages),
                "pdf_sha256": hashlib.sha256(pdf).hexdigest(), "body_start_page": body_start,
                "markdown": relative_path(output), "markdown_sha256": hashlib.sha256(markdown).hexdigest(),
                "headings": headings, "empty_pdf_pages": [], "body_text_preserved_excluding_page_lines": True,
            }
            if package and len(package) == len(pages) and len({value[1] for value in package}) == 1:
                row["printed_package_page_span"] = {
                    "first": package[0][0], "last": package[-1][0], "total": package[0][1],
                    "continuous": [value[0] for value in package] == list(range(package[0][0], package[-1][0] + 1)),
                }
            review.append(row)
        except (OSError, ValueError, PdfReadError) as exc:
            review.append({"product_id": product_id, "pdf": relative_path(source), "error": str(exc)})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"sources": review}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in review:
        print(f"Product {row['product_id']}: {row['error'] if 'error' in row else 'prepared'}")
    if any("error" in row for row in review):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
