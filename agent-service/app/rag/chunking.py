from uuid import UUID, uuid4, uuid5

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.rag.models import ParentChunk


def split_clause_markdown(
    markdown: str,
    product_id: int,
    clause_name: str,
    *,
    version_id: UUID | None = None,
) -> tuple[list[ParentChunk], list[Document]]:
    section_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")],
        strip_headers=True,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "；", ";", "，", ","],
        keep_separator="end",
    )
    parents: list[ParentChunk] = []
    children: list[Document] = []
    for section_number, section in enumerate(section_splitter.split_text(markdown)):
        parent_id = (
            uuid5(version_id, f"parent:{product_id}:{section_number}")
            if version_id is not None else uuid4()
        )
        section_path = list(section.metadata.values())
        parents.append(ParentChunk(
            id=parent_id,
            product_id=product_id,
            version_id=version_id,
            clause_name=clause_name,
            section_path=section_path,
            content=section.page_content,
        ))
        section.metadata = {"product_id": product_id, "parent_id": str(parent_id)}
        section_header = "\n".join(section_path) + "\n"
        for child_number, child in enumerate(child_splitter.split_documents([section])):
            child.page_content = section_header + child.page_content
            if version_id is not None:
                child.metadata.update(pk=str(uuid5(parent_id, f"child:{child_number}")), version_id=str(version_id))
            children.append(child)
    return parents, children
