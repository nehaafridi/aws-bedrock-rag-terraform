# aws-bedrock-rag-terraform
Production-grade Infrastructure as Code (Terraform) and Python Agentic RAG pipeline using AWS Bedrock, OpenSearch Serverless, and LangGraph.
# Agentic RAG Pipeline (AWS Bedrock, OpenSearch Serverless & LangGraph)

End-to-end Retrieval-Augmented Generation (RAG) and multi-step agentic workflow in Python using **Amazon Bedrock**, **Amazon OpenSearch Serverless**, and **LangGraph**—with structured prompt guardrails and grounded retrieval.

## 🏗️ Architecture Flow
`User Query` → `LangGraph Agent (Query Routing)` → `OpenSearch Serverless (Vector Retrieval)` → `Amazon Bedrock (LLM + Guardrails)` → `Grounded Response`

## 📂 Repository Structure
- `rag_agent.py` — Core Python RAG & LangGraph agent orchestration pipeline.
- `main.tf` — Infrastructure provisioning for AWS Bedrock & OpenSearch Serverless.

## 🛠️ Tech Stack
- **AI & Orchestration:** Python, LangGraph, Amazon Bedrock
- **Vector Search:** Amazon OpenSearch Serverless
- **Guardrails:** Grounded retrieval & structured prompt validation
