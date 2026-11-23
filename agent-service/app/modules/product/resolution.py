import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ProductMatch:
    id: int
    name: str
    status: str


@dataclass(frozen=True, slots=True)
class ProductResolution:
    status: Literal["resolved", "ambiguous", "not_found"]
    products: tuple[ProductMatch, ...] = ()


def _normalize(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text).casefold()
        if not char.isspace() and char not in "()"
    )


# Product names and availability are read from the catalog. This mapping adds
# aliases to those names, including the family names shared by two variants.
_ALIASES = {
    _normalize(name): aliases
    for name, aliases in {
        "达尔文宝贝计划12号": ("达尔文宝贝12号", "信美相互星辰守护B款"),
        "达尔文12号重大疾病保险": ("达尔文12号", "复星联合优选K重疾险"),
        "复星联合医联有盟重疾险": ("医联有盟",),
        "复星联合星相守2号长期医疗险（个人版）": (
            "星相守2号", "星相守2号长期医疗险", "星相守2号个人版",
            "星相守2号的个人版", "星相守2号长期医疗险个人版",
        ),
        "复星联合星相守2号长期医疗险（转保版）": (
            "星相守2号", "星相守2号长期医疗险", "星相守2号转保版",
            "星相守2号的转保版", "星相守2号长期医疗险转保版",
        ),
        "众安尊享e生百万医疗险2026版": ("尊享e生2026", "尊享e生百万医疗险2026版"),
        "中英人寿福满佳C款（悦享版）": ("福满佳C款悦享版",),
        "太保福有余2025": ("福有余2025", "太平洋福有余2025"),
        "新华人寿E增福优享版": ("新华E增福优享版", "E增福优享版"),
        "太平洋小蜜蜂6号综合意外险": (
            "小蜜蜂6号", "小蜜蜂6号标准版", "小蜜蜂6号的标准版", "小蜜蜂6号综合意外险",
        ),
        "太平洋小蜜蜂6号玫瑰版综合意外险": (
            "小蜜蜂6号", "小蜜蜂6号玫瑰版", "小蜜蜂6号的玫瑰版", "小蜜蜂6号玫瑰版综合意外险",
        ),
        "人保小学童2号Pro学平险": ("小学童2号Pro",),
    }.items()
}

_PENDING_LABELS = {
    _normalize(name): labels
    for name, labels in {
        "复星联合星相守2号长期医疗险（个人版）": ("个人版",),
        "复星联合星相守2号长期医疗险（转保版）": ("转保版",),
        "太平洋小蜜蜂6号综合意外险": ("标准版",),
        "太平洋小蜜蜂6号玫瑰版综合意外险": ("玫瑰版",),
    }.items()
}


def _ascii_word(char: str) -> bool:
    return char.isascii() and char.isalnum()


def match_products(query: str, candidates: Sequence[ProductMatch]) -> ProductResolution:
    text = _normalize(query)
    matches: list[tuple[int, int, ProductMatch]] = []
    for product in candidates:
        name = _normalize(product.name)
        aliases = (name, *_ALIASES.get(name, ()))
        for alias in dict.fromkeys(map(_normalize, aliases)):
            if not alias:
                continue
            for match in re.finditer(re.escape(alias), text):
                start, end = match.span()
                if start and _ascii_word(alias[0]) and _ascii_word(text[start - 1]):
                    continue
                if end < len(text) and _ascii_word(alias[-1]) and _ascii_word(text[end]):
                    continue
                matches.append((start, end, product))

    # A longer variant name supersedes the family name within the same mention.
    # Shared aliases of equal length and disjoint mentions both remain candidates.
    kept: list[tuple[int, int, ProductMatch]] = []
    for start, end, product in sorted(matches, key=lambda match: match[0] - match[1]):
        if not any(
            start < other_end and other_start < end and end - start < other_end - other_start
            for other_start, other_end, _ in kept
        ):
            kept.append((start, end, product))

    products = tuple(sorted({product for _, _, product in kept}, key=lambda product: product.id))
    if not products:
        return ProductResolution("not_found")
    return ProductResolution("resolved" if len(products) == 1 else "ambiguous", products)


async def resolve_product(query: str) -> ProductResolution:
    if not query.strip():
        return ProductResolution("not_found")

    from app.infra.database import AsyncSessionFactory
    from .service import ProductService

    async with AsyncSessionFactory() as session:
        rows = await ProductService(session).list_product_directory()
    return match_products(query, [ProductMatch(*row) for row in rows])


def select_pending_product(reply: str, candidates: Sequence[ProductMatch]) -> ProductMatch | None:
    text = _normalize(reply).strip("。,.!?，")
    for prefix in ("我买的是", "我问的是", "我说的是", "我选", "就是", "选", "是"):
        if text.startswith(prefix):
            text = text.removeprefix(prefix)
            break

    if number := re.fullmatch(r"(?:第)?([1-9][0-9]{0,2})(?:个|项)?", text):
        index = int(number[1]) - 1
        return candidates[index] if index < len(candidates) else None

    matches = []
    for product in candidates:
        name = _normalize(product.name)
        labels = (name, *_ALIASES.get(name, ()), *_PENDING_LABELS.get(name, ()))
        if text in map(_normalize, labels):
            matches.append(product)
    return matches[0] if len(matches) == 1 else None
