"""
graph.py
Defines the LangGraph state machine:

  Researcher  --draft-->  Critic
      ^                      |
      |___ REVISE (loop) ____|
                              |
                          APPROVED --> END

The Researcher pulls context from two sources:
  1. The ingested PDF (local Qdrant vector search)
  2. Live web search (Tavily)
and drafts an answer. The Critic reviews the draft and either approves it
or sends it back with feedback, up to MAX_REVISIONS times.
"""

import os
from typing import TypedDict
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, END

load_dotenv()

QDRANT_PATH = "local_qdrant"
COLLECTION_NAME = "financial_docs"
MAX_REVISIONS = 2

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
tavily = TavilySearchResults(max_results=5)


class AgentState(TypedDict):
    question: str
    doc_context: str
    web_context: str
    draft: str
    critique: str
    approved: bool
    revision_count: int


def get_vectorstore() -> QdrantVectorStore:
    if not os.path.exists(QDRANT_PATH):
        raise FileNotFoundError(
            f"'{QDRANT_PATH}' not found. Run `python ingest.py` first."
        )
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
    )


def researcher_node(state: AgentState) -> AgentState:
    question = state["question"]

    vs = get_vectorstore()
    doc_hits = vs.similarity_search(question, k=4)
    doc_context = "\n\n".join(d.page_content for d in doc_hits)

    web_results = tavily.invoke({"query": question})
    web_context = "\n\n".join(r.get("content", "") for r in web_results)

    prior_critique = state.get("critique", "")
    revision_note = (
        f"Address this critique from your editor before answering again:\n{prior_critique}\n"
        if prior_critique
        else ""
    )

    prompt = f"""You are a financial research analyst.

Question: {question}

Filing excerpts:
{doc_context}

Recent web search results:
{web_context}

{revision_note}
Write a clear, well-organized answer. For each point, note whether it comes
from the filing or from recent web news. Do not invent facts that aren't
supported by the context above."""

    draft = llm.invoke(prompt).content

    return {
        **state,
        "doc_context": doc_context,
        "web_context": web_context,
        "draft": draft,
        "revision_count": state.get("revision_count", 0) + 1,
    }


def critic_node(state: AgentState) -> AgentState:
    prompt = f"""You are a strict editor reviewing a financial research draft.

Question: {state['question']}

Draft:
{state['draft']}

Check for: unsupported claims, missing citations to the filing vs. the web
source, and vague language. Reply with "APPROVED" on the first line if it's
good enough to publish. Otherwise reply "REVISE" on the first line followed
by concrete, actionable feedback."""

    result = llm.invoke(prompt).content
    approved = result.strip().upper().startswith("APPROVED")

    return {**state, "critique": result, "approved": approved}


def route_after_critic(state: AgentState) -> str:
    if state["approved"] or state["revision_count"] >= MAX_REVISIONS:
        return "end"
    return "revise"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("researcher", researcher_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("researcher")
    graph.add_edge("researcher", "critic")
    graph.add_conditional_edges(
        "critic", route_after_critic, {"revise": "researcher", "end": END}
    )

    return graph.compile()


def run_query(question: str) -> AgentState:
    app = build_graph()
    initial_state: AgentState = {
        "question": question,
        "doc_context": "",
        "web_context": "",
        "draft": "",
        "critique": "",
        "approved": False,
        "revision_count": 0,
    }
    return app.invoke(initial_state)
