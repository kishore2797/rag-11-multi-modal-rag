# 🖼️ RAG Tutorial 11 — Multi-Modal RAG

<p align="center">
  <a href="https://github.com/kishore2797/mastering-rag"><img src="https://img.shields.io/badge/Series-Mastering_RAG-blue?style=for-the-badge" /></a>
  <img src="https://img.shields.io/badge/Part-11_of_16-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Difficulty-Advanced-orange?style=for-the-badge" />
</p>

> **Part of the [Mastering RAG](https://github.com/kishore2797/mastering-rag) tutorial series**  
> Previous: [10 — Self-Reflective RAG](https://github.com/kishore2797/rag-10-self-reflective-rag) | Next: [12 — Graph RAG](https://github.com/kishore2797/rag-12-graph-rag)

---

## 🌍 Real-World Scenario

> A financial analyst uploads a 100-page annual report. Page 23 has a revenue chart (image), page 45 has a comparison table, and page 60 has the CEO's text commentary. The analyst asks: "What drove the revenue increase in Q3?" **Text-only RAG** finds the CEO commentary but misses the chart showing the spike and the table breaking down revenue by segment. **Multi-modal RAG** retrieves all three — text, chart, and table — giving the LLM the full picture for a complete answer.

---

## 🏗️ What You'll Build

A RAG pipeline that handles **text, images, and tables** in a unified retrieval system. CLIP embeddings map text and images into the same vector space, enabling cross-modality search: a text query can find relevant images, and vice versa.

```
Ingest:  Text chunks ──→ Text embeddings  ──→ ┐
         Images      ──→ CLIP embeddings  ──→ ├──→ Unified Chroma Store
         Tables      ──→ Table embeddings ──→ ┘

Query:   "Show revenue chart" ──→ Retrieve text + images + tables ──→ LLM ──→ Answer
```

## 🔑 Key Concepts

- **CLIP embeddings**: text and images share the same vector space
- **Cross-modality retrieval**: text query finds images, image query finds text
- **Table handling**: structured data requires special extraction and embedding
- **Modality-aware context assembly**: the LLM receives mixed text/image/table context
- **Unified vector store**: one collection, metadata tracks modality

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11+ · FastAPI · CLIP (OpenAI) · ChromaDB · Pillow |
| Frontend | React 19 · Vite · Tailwind CSS |

## 🚀 Quick Start

### Backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8005
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 — ingest text/images/tables, query, view hits by modality.

## 📦 Example

A minimal runnable example is in the `example/` folder:

```bash
cd example
pip install -r requirements.txt
python example.py
```

It stores text and image descriptions in one vector store (full multi-modal uses CLIP for images).

## 📖 What You'll Learn

1. How CLIP maps text and images into the same embedding space
2. How to handle tables (extraction, serialization, embedding)
3. Cross-modality retrieval patterns
4. Assembling multi-modal context for the LLM
5. When multi-modal RAG is essential (reports, manuals, research papers)

## 📋 Prerequisites

- Python 3.11+ and Node.js 18+
- Concepts from [Tutorial 05](https://github.com/kishore2797/rag-05-basic-rag-pipeline) (basic RAG pipeline)
- Basic understanding of how images are represented (pixels, embeddings)

## ✏️ Exercises

1. **Image-only retrieval**: Ingest a set of images (charts, diagrams) with captions. Query with text only. How well does CLIP match text queries to relevant images?
2. **Table extraction**: Upload a PDF with complex tables. Does the table parser handle merged cells, multi-line headers, and nested tables?
3. **Modality weighting**: Some queries are better answered by text, others by images. Can you detect the modality preference from the query and weight results accordingly?
4. **Cross-modal verification**: For a query answered by text, check if there's a supporting chart. How often does multi-modal context improve the answer?
5. **Vision LLM integration**: Replace the standard LLM with a vision model (GPT-4V, Gemini Pro Vision). Pass retrieved images directly to the LLM instead of describing them as text.

## ⚠️ Common Mistakes

| Mistake | Why It Happens | How to Fix |
|---------|---------------|------------|
| CLIP embeddings don't match domain-specific images | CLIP is trained on generic internet images | Fine-tune CLIP on your domain, or use image captions as a text proxy |
| Tables lose structure when converted to text | Flattening a table to a string loses column relationships | Serialize tables as Markdown or JSON to preserve structure |
| Image retrieval returns decorative graphics | Logo, background images, dividers are treated as content | Filter out small/low-information images during ingestion |
| Embeddings from different modalities have different score distributions | CLIP text-image similarity scores != text-text similarity scores | Normalize scores per modality before mixing results |

## 📚 Further Reading

- [CLIP: Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020) — The CLIP paper (Radford et al., 2021)
- [Multi-Modal RAG with LangChain](https://blog.langchain.dev/multi-modal-rag-template/) — Framework approach
- [ColPali: Vision-Language Retrieval](https://arxiv.org/abs/2407.01449) — Next-gen multi-modal retrieval using vision models directly
- [Unstructured.io Table Extraction](https://unstructured.io/) — Production-grade table parsing from documents

## ➡️ Next Steps

Head to **[Tutorial 12 — Graph RAG](https://github.com/kishore2797/rag-12-graph-rag)** to add knowledge graph traversal for multi-hop reasoning.

---

<p align="center">
  <sub>Part of <a href="https://github.com/kishore2797/mastering-rag">Mastering RAG — From Zero to Production</a></sub>
</p>
