import os
from typing import TypedDict, List
from langgraph.graph import StateGraph, END

# Optional AWS imports (used when running against live AWS Bedrock & OpenSearch)
try:
    import boto3
    from opensearchpy import OpenSearch, RequestsHttpConnection
    from requests_aws4auth import AWS4Auth
except ImportError:
    boto3 = None


class RAGState(TypedDict):
    query: str
    retrieved_chunks: List[dict]
    response: str
    grounded: bool


def retrieve_documents(state: RAGState) -> RAGState:
    """
    Retrieves relevant runbook chunks from Amazon OpenSearch Serverless.
    Falls back to a local mock chunk when running in demo/dry-run mode.
    """
    query = state["query"]
    opensearch_endpoint = os.getenv("OPENSEARCH_ENDPOINT")

    if not opensearch_endpoint or boto3 is None:
        # Local dry-run sample grounded in NOC/API Gateway troubleshooting
        if "502" in query or "timeout" in query.lower():
            return {
                **state,
                "retrieved_chunks": [
                    {
                        "source": "examples/runbook_api_gateway_502.md",
                        "chunk_id": 4,
                        "content": (
                            "502 Bad Gateway errors after deployment are commonly caused "
                            "by upstream Lambda cold-start timeouts exceeding API Gateway limits. "
                            "Verify provisioned concurrency and timeout thresholds before rollback."
                        ),
                    }
                ],
            }
        return {**state, "retrieved_chunks": []}

    # Production OpenSearch Serverless query placeholder using SigV4
    region = os.getenv("AWS_REGION", "us-east-1")
    credentials = boto3.Session().get_credentials()
    awsauth = AWS4Auth(
        credentials.access_key,
        credentials.secret_key,
        region,
        "aoss",
        session_token=credentials.token,
    )
    client = OpenSearch(
        hosts=[{"host": opensearch_endpoint, "port": 443}],
        http_auth=awsauth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
    )
    res = client.search(
        index=os.getenv("OPENSEARCH_INDEX", "runbooks-index"),
        body={"size": 3, "query": {"match": {"content": query}}},
    )
    chunks = [hit["_source"] for hit in res.get("hits", {}).get("hits", [])]
    return {**state, "retrieved_chunks": chunks}


def guardrail_and_generate(state: RAGState) -> RAGState:
    """
    Applies a missing-context guardrail before invoking Amazon Bedrock.
    """
    chunks = state.get("retrieved_chunks", [])
    if not chunks:
        return {
            **state,
            "grounded": False,
            "response": (
                "Insufficient context in the indexed runbooks to answer this query safely. "
                "Please ingest the relevant logs or runbook before retrying."
            ),
        }

    context_text = "\n\n".join(
        f"[{c.get('source', 'unknown')} #chunk-{c.get('chunk_id', 0)}]: {c.get('content', '')}"
        for c in chunks
    )

    # Dry-run fallback response when AWS credentials are not configured
    if os.getenv("USE_BEDROCK", "false").lower() != "true" or boto3 is None:
        return {
            **state,
            "grounded": True,
            "response": (
                "Root Cause: Upstream Lambda cold-start timeouts matched recent 502 Bad Gateway "
                "entries in the indexed runbooks.\n"
                "Recommended Action: Verify provisioned concurrency and re-check timeout thresholds "
                "before rollback.\n"
                f"Citations: {chunks[0].get('source')} (chunk #{chunks[0].get('chunk_id')})"
            ),
        }

    bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
    model_id = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
    prompt = (
        "You are an SRE/AI troubleshooting assistant. Answer ONLY using the provided context. "
        "Include exact citations. If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {state['query']}\n"
    )
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "messages": [{"role": "user", "content": prompt}],
    }
    import json
    resp = bedrock.invoke_model(modelId=model_id, body=json.dumps(body))
    result = json.loads(resp["body"].read())
    answer = result["content"][0]["text"]
    return {**state, "grounded": True, "response": answer}


def build_rag_graph():
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("generate", guardrail_and_generate)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


if __name__ == "__main__":
    app = build_rag_graph()
    sample_query = (
        "Why did API Gateway return 502 errors after the last deployment, "
        "and which runbook step fixes it?"
    )
    output = app.invoke({"query": sample_query, "retrieved_chunks": [], "response": "", "grounded": False})
    print(f"Grounded: {output['grounded']}\n")
    print(output["response"])
