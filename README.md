# Agentic RAG Pipeline (AWS Bedrock, OpenSearch Serverless & LangGraph)

End-to-end Retrieval-Augmented Generation (RAG) and multi-step agentic workflow in Python using **Amazon Bedrock**, **Amazon OpenSearch Serverless**, and **LangGraph**—with structured prompt guardrails and grounded retrieval.

## 🏗️ Architecture Flow
`Input (Logs / Runbooks)` → `Semantic Chunking & Embeddings` → `Amazon Bedrock / OpenSearch Serverless` → `LangGraph Agent (Routing & Guardrails)` → `Grounded Output`

## 💬 Sample Query & Response
- **Input Query:** `"Why did API Gateway return 502 errors after the last deployment, and which runbook step fixes it?"`
- **Grounded Response:**
  > **Root Cause:** Upstream Lambda cold-start timeouts matched recent `502 Bad Gateway` entries in the indexed runbooks.  
  > **Recommended Action:** Verify provisioned concurrency in `rag_agent.py` context and re-check timeout thresholds before rollback.  
  > **Citations:** `runbook_api_gateway_502.md` (chunk #4)

## 📂 Repository Structure
- `rag_agent.py` — Core Python RAG & LangGraph agent orchestration pipeline.
- `main.tf` — Infrastructure provisioning for AWS Bedrock & OpenSearch Serverless.

## 🛠️ Tech Stack
- **AI & Orchestration:** Python, LangGraph, Amazon Bedrock
- **Vector Search:** Amazon OpenSearch Serverless
- **Guardrails:** Grounded retrieval & structured prompt validation
