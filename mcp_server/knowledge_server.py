from mcp.server.fastmcp import FastMCP
from ingestion.vectorstore import search, get_collection

mcp = FastMCP("knowledge-base")


@mcp.tool()
def search_knowledge_base(question: str, top_k: int = 4) -> list[dict]:
    """Search the indexed documents and return the most relevant chunks
    with their source file, page number, and similarity score."""
    return search(question, k=top_k)


@mcp.tool()
def list_indexed_sources() -> list[str]:
    """List the document files currently indexed in the knowledge base."""
    metas = get_collection().get()["metadatas"]
    return sorted({m["source"] for m in metas})


if __name__ == "__main__":
    mcp.run(transport="stdio")