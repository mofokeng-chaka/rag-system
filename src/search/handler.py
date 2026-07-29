"""
Phase 4: Advanced Search Architecture
Implements hybrid search (vector + keyword) and reranking with Amazon Bedrock.
"""

import json
import os
import boto3
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

OPENSEARCH_ENDPOINT = os.environ.get('OPENSEARCH_ENDPOINT', '')
REGION = os.environ.get('REGION', 'us-east-1')
INDEX_NAME = 'technical-documentation'

bedrock_runtime = boto3.client('bedrock-runtime')


def lambda_handler(event, context):
    """Handle search requests - supports vector, keyword, hybrid, and reranked search."""
    try:
        # Parse input - could come from API Gateway or Step Functions
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        else:
            body = event

        query = body.get('query', '')
        search_type = body.get('search_type', 'hybrid')
        top_k = body.get('top_k', 10)
        rerank = body.get('rerank', True)
        queries = body.get('queries', [query] if query else [])

        if not queries:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Query is required'})
            }

        opensearch_client = get_opensearch_client()

        # Execute search based on type
        all_results = []
        for q in queries:
            if search_type == 'vector':
                results = vector_search(q, opensearch_client, top_k)
            elif search_type == 'keyword':
                results = keyword_search(q, opensearch_client, top_k)
            elif search_type == 'hybrid':
                results = hybrid_search(q, opensearch_client, top_k)
            else:
                return {
                    'statusCode': 400,
                    'body': json.dumps({'error': f'Invalid search_type: {search_type}'})
                }
            all_results.extend(results)

        # Deduplicate results by chunk_id
        seen = set()
        unique_results = []
        for result in all_results:
            chunk_id = result['_source'].get('chunk_id', result['_id'])
            if chunk_id not in seen:
                seen.add(chunk_id)
                unique_results.append(result)

        # Apply reranking if requested
        if rerank and unique_results:
            final_results = rerank_results(
                queries[0], unique_results, bedrock_runtime, top_k
            )
        else:
            final_results = unique_results[:top_k]

        return {
            'statusCode': 200,
            'body': json.dumps({
                'query': queries[0] if queries else '',
                'search_type': search_type,
                'reranked': rerank,
                'result_count': len(final_results),
                'results': format_results(final_results)
            })
        }

    except Exception as e:
        print(f"Search error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }


def get_opensearch_client():
    """Create authenticated OpenSearch Serverless client."""
    credentials = boto3.Session().get_credentials()
    awsauth = AWS4Auth(
        credentials.access_key,
        credentials.secret_key,
        REGION,
        'aoss',
        session_token=credentials.token
    )

    host = OPENSEARCH_ENDPOINT.replace('https://', '')
    client = OpenSearch(
        hosts=[{'host': host, 'port': 443}],
        http_auth=awsauth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=30
    )
    return client


def generate_query_embedding(query_text):
    """Generate embedding for a search query using Titan V2."""
    response = bedrock_runtime.invoke_model(
        modelId='amazon.titan-embed-text-v2:0',
        contentType='application/json',
        accept='application/json',
        body=json.dumps({
            'inputText': query_text,
            'dimensions': 1024,
            'normalize': True
        })
    )
    result = json.loads(response['body'].read())
    return result['embedding']


def vector_search(query_text, opensearch_client, top_k=10):
    """Pure vector similarity search."""
    query_embedding = generate_query_embedding(query_text)

    search_body = {
        "size": top_k,
        "query": {
            "knn": {
                "vector_embedding": {
                    "vector": query_embedding,
                    "k": top_k
                }
            }
        },
        "_source": ["text", "title", "document_id", "chunk_id", "metadata"]
    }

    response = opensearch_client.search(index=INDEX_NAME, body=search_body)
    return response['hits']['hits']


def keyword_search(query_text, opensearch_client, top_k=10):
    """Pure keyword/BM25 text search."""
    search_body = {
        "size": top_k,
        "query": {
            "multi_match": {
                "query": query_text,
                "fields": ["text^3", "title^5"],
                "fuzziness": "AUTO"
            }
        },
        "_source": ["text", "title", "document_id", "chunk_id", "metadata"]
    }

    response = opensearch_client.search(index=INDEX_NAME, body=search_body)
    return response['hits']['hits']


def hybrid_search(query_text, opensearch_client, top_k=20):
    """Hybrid search combining vector similarity (75%) and keyword match (25%)."""
    query_embedding = generate_query_embedding(query_text)

    search_body = {
        "size": top_k,
        "query": {
            "bool": {
                "should": [
                    # Vector similarity component (75% weight via boost)
                    {
                        "knn": {
                            "vector_embedding": {
                                "vector": query_embedding,
                                "k": top_k
                            }
                        }
                    },
                    # Keyword match component (25% weight)
                    {
                        "multi_match": {
                            "query": query_text,
                            "fields": ["text^3", "title^5"],
                            "fuzziness": "AUTO",
                            "boost": 0.33  # ~25% relative weight
                        }
                    }
                ]
            }
        },
        "_source": ["text", "title", "document_id", "chunk_id", "metadata"]
    }

    response = opensearch_client.search(index=INDEX_NAME, body=search_body)
    return response['hits']['hits']


def rerank_results(query, search_results, bedrock_client, top_k=5):
    """Rerank search results using Amazon Bedrock Claude for relevance scoring."""
    if not search_results:
        return []

    texts = [r['_source']['text'][:500] for r in search_results]

    # Use Claude to score relevance of each result
    passages_text = "\n\n".join([
        f"[Passage {i+1}]: {text}" for i, text in enumerate(texts)
    ])

    try:
        response = bedrock_client.invoke_model(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",
            contentType="application/json",
            accept="application/json",
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1024,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Given this query: \"{query}\"\n\n"
                            f"Rate the relevance of each passage on a scale of 0-10. "
                            f"Return ONLY a JSON array of numbers representing scores "
                            f"for passages 1 through {len(texts)}.\n\n"
                            f"{passages_text}"
                        )
                    }
                ]
            })
        )

        result = json.loads(response['body'].read())
        scores_text = result['content'][0]['text']

        # Parse scores from the response
        scores = json.loads(scores_text)

        # Pair results with scores and sort
        scored_results = []
        for i, score in enumerate(scores):
            if i < len(search_results):
                scored_results.append({
                    'score': float(score),
                    'result': search_results[i]
                })

        scored_results.sort(key=lambda x: x['score'], reverse=True)
        return [sr['result'] for sr in scored_results[:top_k]]

    except Exception as e:
        print(f"Reranking failed: {str(e)}, returning original order")
        return search_results[:top_k]


def format_results(results):
    """Format search results for API response."""
    formatted = []
    for i, result in enumerate(results):
        source = result.get('_source', result) if isinstance(result, dict) and '_source' in result else result
        formatted.append({
            'rank': i + 1,
            'chunk_id': source.get('chunk_id', ''),
            'document_id': source.get('document_id', ''),
            'text': source.get('text', '')[:500],
            'metadata': source.get('metadata', {}),
            'score': result.get('_score', 0) if isinstance(result, dict) else 0
        })
    return formatted
