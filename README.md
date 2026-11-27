# Pinecone Hybrid Search

A small LangChain notebook that indexes sample text in Pinecone and retrieves it
using both dense embeddings and sparse BM25 vectors.

## Setup

1. Create and activate a virtual environment, then install the dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Set the environment variables before starting the notebook kernel:

   ```dotenv
   PINECONE_API_KEY=your-pinecone-api-key
   PINECONE_INDEX_NAME=langchain-hybrid-search
   HF_TOKEN=your-huggingface-token
   ```

   The notebook initializes the Pinecone client in its first code cell, before
   it calls `load_dotenv()`. Make sure these values are already available to
   the kernel when you run that first cell (for example, export them in the
   terminal or load `.env` before initializing Pinecone).

3. Open `experiments.ipynb`, select the `.venv` Python kernel, and run the
   notebook cells from top to bottom. The notebook creates the Pinecone index
   if it does not exist. Its current index configuration is 384 dimensions,
   `dotproduct`, AWS `us-east-1`.

## Important: keep the namespace consistent

The retriever queries the `langchain-hybrid-search` namespace. Its `add_texts()`
method does not automatically use the retriever's configured namespace, so pass
it explicitly when indexing:

```python
retriever.add_texts(
    sentences,
    namespace="langchain-hybrid-search",
)
```

If you omit `namespace`, Pinecone writes the vectors to the default namespace,
and searches in `langchain-hybrid-search` will return no matches. After changing
the insert call, rerun the insert cell and then the query cell. Previously
inserted vectors in the default namespace are not moved automatically.

The sample query is:

```python
retriever.invoke("when did i visit paris")
```

It should return the Paris sentence among its results.
