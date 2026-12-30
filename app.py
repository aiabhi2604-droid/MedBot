import os
from typing import Any, Protocol

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_openai import ChatOpenAI

from src.prompt import build_prompt
from src.store_index import PROJECT_ROOT, get_index_name, load_vector_store


MAX_QUESTION_LENGTH = 1000


class QuestionAnswerChain(Protocol):
    def invoke(self, input: dict[str, str]) -> dict[str, Any]: ...


def build_rag_chain() -> QuestionAnswerChain:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise RuntimeError(
            "OPENAI_API_KEY is required. Set it in the environment or project .env file."
        )

    vector_store = load_vector_store(get_index_name())
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        use_responses_api=True,
    )
    answer_chain = create_stuff_documents_chain(llm, build_prompt())
    return create_retrieval_chain(retriever, answer_chain)


def create_app(rag_chain: QuestionAnswerChain | None = None) -> Flask:
    app = Flask(__name__)
    app.config["RAG_CHAIN"] = rag_chain

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True)
        question = payload.get("question") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="Enter a question to get started."), 400
        question = question.strip()
        if len(question) > MAX_QUESTION_LENGTH:
            return jsonify(
                error=f"Please keep questions under {MAX_QUESTION_LENGTH} characters."
            ), 400

        chain = app.config["RAG_CHAIN"]
        if chain is None:
            chain = build_rag_chain()
            app.config["RAG_CHAIN"] = chain

        result = chain.invoke({"input": question})
        answer = result.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("The retrieval chain returned no answer.")
        return jsonify(answer=answer)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5055")),
        debug=False,
    )