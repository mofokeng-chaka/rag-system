"""
Phase 3: Vector Store Implementation
Sets up and manages OpenSearch Serverless index for vector search.
"""

import json
import os
import boto3
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

OPENSEARCH_ENDPOINT = os.environ.get('OPENSEARCH_ENDPOINT', '')
REGION = os.environ.get('REGION', 'us-east-1')
INDEX_NAME = 'technical-documentation'


def get_opensearch_client():
    """Create an authenticated OpenSearch Serverless client."""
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


def create_index(client=None):
    """Create the OpenSearch index with vector field mapping."""
    if client is None:
        client = get_opensearch_client()

    index_body = {
        "settings": {
            "index": {
                "number_of_shards": 2,
                "number_of_replicas": 0,
                "knn": True,
                "knn.algo_param.ef_search": 100
            }
        },
        "mappings": {
            "properties": {
                "text": {"type": "text"},
                "title": {"type": "text"},
                "document_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "metadata": {
                    "type": "object",
                    "enabled": True
                },
                "vector_embedding": {
                    "type": "knn_vector",
                    "dimension": 1024,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "nmslib",
                        "parameters": {
                            "ef_construction": 128,
                            "m": 16
                        }
                    }
                }
            }
        }
    }

    try:
        if client.indices.exists(index=INDEX_NAME):
            print(f"Index '{INDEX_NAME}' already exists")
            return {"status": "exists"}

        response = client.indices.create(index=INDEX_NAME, body=index_body)
        print(f"Index created: {response}")
        return {"status": "created", "response": response}
    except Exception as e:
        print(f"Error creating index: {str(e)}")
        return {"status": "error", "error": str(e)}


def delete_index(client=None):
    """Delete the OpenSearch index."""
    if client is None:
        client = get_opensearch_client()

    try:
        if client.indices.exists(index=INDEX_NAME):
            response = client.indices.delete(index=INDEX_NAME)
            return {"status": "deleted", "response": response}
        return {"status": "not_found"}
    except Exception as e:
        return {"status": "error", "error": str(e)}


def index_document(client, chunk_id, document_id, text, metadata, embedding):
    """Index a single document into OpenSearch."""
    document = {
        'text': text,
        'document_id': document_id,
        'chunk_id': chunk_id,
        'metadata': metadata,
        'vector_embedding': embedding
    }

    response = client.index(
        index=INDEX_NAME,
        body=document
    )
    return response


def bulk_index_documents(client, documents):
    """Bulk index multiple documents into OpenSearch."""
    from opensearchpy.helpers import bulk

    actions = []
    for doc in documents:
        action = {
            '_index': INDEX_NAME,
            '_id': doc['chunk_id'],
            '_source': {
                'text': doc['text'],
                'document_id': doc['document_id'],
                'chunk_id': doc['chunk_id'],
                'metadata': doc.get('metadata', {}),
                'vector_embedding': doc['embedding']
            }
        }
        actions.append(action)

    success, errors = bulk(client, actions, raise_on_error=False)
    return {'success': success, 'errors': errors}


def vector_search(query_embedding, client=None, top_k=10):
    """Perform vector similarity search."""
    if client is None:
        client = get_opensearch_client()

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

    response = client.search(index=INDEX_NAME, body=search_body)
    return response['hits']['hits']


def keyword_search(query_text, client=None, top_k=10):
    """Perform keyword-based text search."""
    if client is None:
        client = get_opensearch_client()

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

    response = client.search(index=INDEX_NAME, body=search_body)
    return response['hits']['hits']


def get_index_stats(client=None):
    """Get statistics about the index."""
    if client is None:
        client = get_opensearch_client()

    try:
        stats = client.indices.stats(index=INDEX_NAME)
        count = client.count(index=INDEX_NAME)
        return {
            'document_count': count['count'],
            'index_size': stats['indices'].get(INDEX_NAME, {}).get('total', {}).get('store', {}).get('size_in_bytes', 0)
        }
    except Exception as e:
        return {'error': str(e)}
