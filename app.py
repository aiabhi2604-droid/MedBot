import json
import os
from collections.abc import Iterator
from io import BytesIO
from typing import Any, Protocol

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_openai import ChatOpenAI
from openai import OpenAI

from src.prompt import build_prompt
from src.store_index import PROJECT_ROOT, get_index_name, load_vector_store


MAX_QUESTION_LENGTH = 1000
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_MESSAGE_LENGTH = 4000
MAX_AUDIO_SIZE = 25 * 1024 * 1024
ALLOWED_AUDIO_EXTENSIONS = {"mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm"}


class QuestionAnswerChain(Protocol):
    def stream(self, input: dict[str, Any]) -> Iterator[dict[str, Any]]: ...


class ScribeClient(Protocol):
    audio: Any
    responses: Any


def parse_conversation_history(value: Any) -> tuple[list[tuple[str, str]] | None, str | None]:
    if value is None:
        value = []
    if not isinstance(value, list):
        return None, "Conversation history must be a list."
    if len(value) > MAX_HISTORY_MESSAGES:
        return None, "Too much conversation history. Start a new conversation."

    history = []
    for message in value:
        if not isinstance(message, dict):
            return None, "Each conversation history entry must include a role and message."
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
            return None, "Conversation history contains an invalid entry."
        if len(content) > MAX_HISTORY_MESSAGE_LENGTH:
            return None, "A conversation history message is too long."
        history.append(("human" if role == "user" else "ai", content))
    return history, None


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


def create_app(
    rag_chain: QuestionAnswerChain | None = None,
    scribe_client: ScribeClient | None = None,
) -> Flask:
    app = Flask(__name__)
    app.config["RAG_CHAIN"] = rag_chain
    app.config["SCRIBE_CLIENT"] = scribe_client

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

        history_value = payload.get("history") if isinstance(payload, dict) else None
        history, history_error = parse_conversation_history(history_value)
        if history_error:
            return jsonify(error=history_error), 400

        chain = app.config["RAG_CHAIN"]
        if chain is None:
            chain = build_rag_chain()
            app.config["RAG_CHAIN"] = chain

        def stream_answer():
            received_answer = False
            for chunk in chain.stream({"input": question, "chat_history": history}):
                token = chunk.get("answer")
                if isinstance(token, str) and token:
                    received_answer = True
                    yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"

            if not received_answer:
                error = {"error": "The retrieval chain returned no answer."}
                yield f"data: {json.dumps(error)}\n\n"
                return

            yield 'data: {"done": true}\n\n'

        return Response(
            stream_with_context(stream_answer()),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/scribe")
    def scribe():
        load_dotenv(PROJECT_ROOT / ".env")
        if not os.getenv("OPENAI_API_KEY", "").strip():
            return jsonify(error="OPENAI_API_KEY is required for transcription."), 400

        template = request.form.get("template", "").strip()
        if not template:
            return jsonify(error="Enter or paste the note template you want to use."), 400
        if len(template) > MAX_HISTORY_MESSAGE_LENGTH:
            return jsonify(error="The template is too long."), 400

        audio = request.files.get("audio")
        if audio is None or not audio.filename:
            return jsonify(error="Upload or record an audio file."), 400

        extension = audio.filename.rsplit(".", 1)[-1].lower() if "." in audio.filename else ""
        if extension not in ALLOWED_AUDIO_EXTENSIONS:
            return jsonify(
                error="Unsupported audio format. Use MP3, MP4, M4A, WAV, MPEG, or WebM.",
            ), 400

        audio_bytes = audio.stream.read(MAX_AUDIO_SIZE + 1)
        if len(audio_bytes) > MAX_AUDIO_SIZE:
            return jsonify(error="The audio file must be 25 MB or smaller."), 413
        if not audio_bytes:
            return jsonify(error="The audio file is empty."), 400

        client = app.config["SCRIBE_CLIENT"]
        if client is None:
            client = OpenAI()
            app.config["SCRIBE_CLIENT"] = client

        try:
            transcription = client.audio.transcriptions.create(
                model=os.getenv("OPENAI_TRANSCRIPTION_MODEL", "whisper-1"),
                file=(audio.filename, BytesIO(audio_bytes), audio.mimetype),
                response_format="text",
            )
            transcript = transcription.strip() if isinstance(transcription, str) else str(transcription).strip()
            if not transcript:
                return jsonify(error="No speech could be transcribed from the audio."), 422

            completion = client.responses.create(
                model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
                instructions=(
                    "You are a medical scribe assistant. Use only the supplied transcript "
                    "and format it according to the physician's template. Do not invent "
                    "patient facts or medical details. If information is absent, leave the "
                    "corresponding section blank. Produce a complete clinical note."
                ),
                input=f"Template:\n{template}\n\nPhysician transcript:\n{transcript}",
            )
            note = completion.output_text
            if not isinstance(note, str) or not note.strip():
                return jsonify(error="The scribe model returned no note."), 502
            return jsonify(transcript=transcript, note=note)
        except Exception as error:
            app.logger.exception("Scribing request failed")
            message = getattr(error, "message", None) or str(error) or "Scribing failed."
            return jsonify(error=message), 502

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5055")),
        debug=False,
    )