# MedBot

MedBot is a Flask-based question-answering app that retrieves relevant passages
from the PDFs in `Data/` and uses an OpenAI chat model to answer questions.
Answers are for educational reference and are not medical advice.

## Setup

Use Python 3.11 or newer. From the repository root:

```bash
conda create -n medbot python=3.12 -y
conda activate medbot
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Add your `OPENAI_API_KEY` and `PINECONE_API_KEY` to `.env`. Keep `.env`
private; it is ignored by Git.

## Index the PDFs

The first time, create the Pinecone index and upload the PDF chunks:

```bash
python -m src.store_index
```

This uses the `sentence-transformers/all-MiniLM-L6-v2` embedding model and
creates a 384-dimensional cosine index. Re-running the command updates the
same chunk IDs rather than adding duplicates.

## Run the app

```bash
python app.py
```

Open [http://127.0.0.1:5055](http://127.0.0.1:5055). The app queries the
existing Pinecone index; it does not re-index the PDFs on startup.

MedBot includes recent turns from the current browser tab when answering
follow-up questions. Conversation history is kept in page memory only; it is
not saved on the server and is cleared when the page is refreshed or closed.

## Notebook

`research/trials.ipynb` is kept as a lightweight exploration notebook. The
reusable implementation lives in `src/` and `app.py`.