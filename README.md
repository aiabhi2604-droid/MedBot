# MedScriber

MedScriber is a Flask medical-reference question-answering app. It extracts text
from PDFs in `Data/`, splits it into chunks, stores embeddings in a Pinecone
vector index, and uses an OpenAI chat model to answer questions from retrieved
passages. Answers are educational reference information, not medical advice.

## Requirements

- Python 3.11 or newer
- A Pinecone account and API key
- An OpenAI API key with access to the configured chat model
- Internet access for package/model downloads and API requests

## 1. Set up the Python environment

Run these commands from the repository root. The following uses Conda:

```bash
conda create -n medscriber python=3.12 -y
conda activate medscriber
python -m pip install -r requirements.txt
```

If you already created the `medscriber` environment, activate it and install or
update the dependencies:

```bash
conda activate medscriber
python -m pip install -r requirements.txt
```

Alternatively, use a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Configure API keys

Create the local environment file from the example:

```bash
cp -n .env.example .env
```

Edit `.env` and set your keys:

```dotenv
OPENAI_API_KEY=your-openai-api-key
PINECONE_API_KEY=your-pinecone-api-key
```

The example also provides defaults for the chat model and Pinecone index:

```dotenv
OPENAI_MODEL=gpt-6-luna
PINECONE_INDEX_NAME=medicalbot
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

Use a chat model available to your OpenAI account and supported by the
configured integration. Change the Pinecone cloud and region if needed for
your Pinecone project. Keep `.env` private; it is ignored by Git. Do not
commit API keys.

## 3. Add source PDFs

Put the PDF files you want MedScriber to search directly in the repository's
`Data/` directory:

```text
Data/
  reference-one.pdf
  reference-two.pdf
```

The loader searches for `*.pdf` in `Data/` (not nested subdirectories). It
extracts text with `PyPDFLoader`; scanned/image-only PDFs may need OCR before
they can be searched.

## 4. Create and populate the Pinecone vector index

From the repository root, run:

```bash
python -m src.store_index
```

This is the indexing command. It loads the PDFs, splits their text into
500-character chunks with 20-character overlap, embeds the chunks using
`sentence-transformers/all-MiniLM-L6-v2`, and writes them to Pinecone. The
embedding model produces 384-dimensional vectors.

You do not need to create the index manually in the Pinecone console. If the
configured index does not exist, this command creates a serverless Pinecone
index using the cloud and region from `.env` (or `aws` and `us-east-1` if
those values are unset), with cosine similarity. It then uploads the chunks.
The first run may take longer while the embedding model is downloaded.

Running the command again uses stable IDs for the same source/page/chunk
content, so those vectors are updated rather than duplicated. If you remove or
replace source PDFs, rerun indexing. Re-indexing does not remove vectors for
PDF content that was deleted or changed; to remove stale content, delete and
recreate the Pinecone index, then run the indexing command again.

The index name must be the same when indexing and when running the app. Set
`PINECONE_INDEX_NAME` in `.env` if you want a name other than `medicalbot`.
The index must have the expected 384 dimensions; the application reports an
error if it finds an index with a different dimension.

## 5. Start the web app

After indexing succeeds, start Flask:

```bash
python app.py
```

Open <http://127.0.0.1:5055> in your browser. Leave the terminal running while
you use the app; press `Ctrl+C` there to stop the server. The default port is
5055. To use another available port:

```bash
PORT=5056 python app.py
```

### Deploying on Render

The repository pins Render to Python 3.12 in `.python-version`. Configure the
Render web service with:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `gunicorn --bind 0.0.0.0:$PORT --timeout 180 app:app`

Set `OPENAI_API_KEY` and any model settings in Render's environment settings.
Add Pinecone credentials and index settings if you also want the reference chat.
Do not commit `.env` or put API keys in the build or start command.

## Scribing and reference chat

The main page is for scribing. The reference chat opens from the round button in
the bottom-right corner, so you can look something up while reviewing a note.
Close it with its close button or `Esc`.

Scribing accepts either:

- a recorded audio file, or
- a live recording made through the browser microphone

Paste the desired note template into the template field, then select
**Generate scribe note**. The app transcribes the audio with OpenAI and asks the
configured chat model to format the transcript according to the template.

Set `OPENAI_TRANSCRIPTION_MODEL=whisper-1` in `.env` if you want to explicitly
configure the transcription model. Audio uploads are limited to 25 MB. Recording
and transcription require `OPENAI_API_KEY`; browser microphone recording requires
HTTPS or localhost and microphone permission.

Review every generated note for accuracy before use. Do not upload protected
health information to an unapproved environment or leave sensitive recordings
on a shared device.

Three synthetic WAV recordings for testing scribing are in
`Data/scrib_audio/`. They contain fictional scenarios and no real patient
information.

The app loads the existing Pinecone index when the first question is asked. It
does not create or populate the index on startup. If the index is missing,
index the PDFs first. Chat answers stream into the page as they are generated.
Recent conversation turns are kept only in the current page; refreshing or
closing the tab clears the history.

## Re-indexing after adding PDFs

Copy the new PDFs into `Data/`, then run the indexing command again:

```bash
python -m src.store_index
```

Restarting the web app is not required for re-indexing, but a new question
will use the updated index. Avoid running multiple indexing jobs against the
same index at once.

## Tests

Run the Flask app tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests use a fake RAG chain and do not call OpenAI or Pinecone.

## Notebook

`research/trials.ipynb` is a lightweight exploration notebook. The reusable
application and indexing code lives in `app.py` and `src/`.

## Troubleshooting

- **`PINECONE_API_KEY is required`**: Set `PINECONE_API_KEY` in the root `.env`
  file, or export it in the shell where you run the command.
- **`OPENAI_API_KEY is required`**: Set `OPENAI_API_KEY` in `.env`. Indexing
  only needs Pinecone credentials; the chat app also needs OpenAI credentials.
- **No PDFs found**: Confirm that `Data/` exists and contains readable `.pdf`
  files directly inside it.
- **Index does not exist**: Run `python -m src.store_index` before starting a
  chat, and confirm `PINECONE_INDEX_NAME` is identical for both commands.
- **Index dimension mismatch**: MedScriber requires a 384-dimensional index for
  its configured embedding model. Use a new index name or delete/recreate the
  incompatible index, then index the PDFs again.
- **Port is already in use or the page will not open**: Check the port printed
  by Flask and open that exact URL. Set `PORT` to a free port, for example
  `PORT=5056 python app.py`.
- **Answers lack text from a PDF**: Check that the PDF contains extractable
  text, that you reran indexing after adding it, and that the app and indexing
  command use the same Pinecone index.
