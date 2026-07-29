"""
Phase 6: Integration Layer - API Gateway Handler
Provides REST API for search, document ingestion, and health checks.
Includes function calling schema for LLM integration.
"""

import json
import os
import uuid
import boto3

s3_client = boto3.client('s3')
sfn_client = boto3.client('stepfunctions')
lambda_client = boto3.client('lambda')

DOCUMENTS_BUCKET = os.environ.get('DOCUMENTS_BUCKET', '')
REGION = os.environ.get('REGION', 'us-east-1')
STATE_MACHINE_ARN = os.environ.get('STATE_MACHINE_ARN', '')


def lambda_handler(event, context):
    """Main API handler - routes requests based on path and method."""
    try:
        path = event.get('path', '')
        method = event.get('httpMethod', '')

        if path == '/health' and method == 'GET':
            return handle_health_check()
        elif path == '/search' and method == 'POST':
            return handle_search(event)
        elif path == '/ingest' and method == 'POST':
            return handle_ingest(event)
        else:
            return response(404, {'error': f'Not found: {method} {path}'})

    except Exception as e:
        print(f"API error: {str(e)}")
        return response(500, {'error': str(e)})


def handle_health_check():
    """Health check endpoint."""
    return response(200, {
        'status': 'healthy',
        'service': 'rag-system',
        'version': '1.0.0',
        'capabilities': [
            'document_processing',
            'embedding_generation',
            'vector_search',
            'hybrid_search',
            'query_expansion',
            'reranking'
        ]
    })


def handle_search(event):
    """Handle search requests - dispatches to search Lambda or Step Functions."""
    body = json.loads(event.get('body', '{}'))
    query = body.get('query', '')
    search_type = body.get('search_type', 'hybrid')
    top_k = body.get('top_k', 5)
    rerank = body.get('rerank', True)
    use_workflow = body.get('use_workflow', False)

    if not query:
        return response(400, {'error': 'Query parameter is required'})

    if use_workflow and STATE_MACHINE_ARN:
        # Use Step Functions for complex query processing
        execution = sfn_client.start_execution(
            stateMachineArn=STATE_MACHINE_ARN,
            name=f"query-{uuid.uuid4().hex[:8]}",
            input=json.dumps({'query': query})
        )
        return response(202, {
            'message': 'Query submitted for processing',
            'execution_arn': execution['executionArn'],
            'status': 'RUNNING'
        })
    else:
        # Direct search via Search Lambda
        search_payload = {
            'query': query,
            'search_type': search_type,
            'top_k': top_k,
            'rerank': rerank
        }

        search_response = lambda_client.invoke(
            FunctionName=f"rag-system-search",
            InvocationType='RequestResponse',
            Payload=json.dumps(search_payload)
        )

        result = json.loads(search_response['Payload'].read())
        if isinstance(result.get('body'), str):
            result_body = json.loads(result['body'])
        else:
            result_body = result.get('body', result)

        return response(200, result_body)


def handle_ingest(event):
    """Handle document ingestion - uploads to S3 for processing."""
    body = json.loads(event.get('body', '{}'))
    content = body.get('content', '')
    filename = body.get('filename', f'document-{uuid.uuid4().hex[:8]}.txt')
    content_type = body.get('content_type', 'text/plain')

    if not content:
        return response(400, {'error': 'Content is required'})

    # Upload to S3 - this triggers the document processor Lambda
    key = f"uploads/{filename}"
    s3_client.put_object(
        Bucket=DOCUMENTS_BUCKET,
        Key=key,
        Body=content.encode('utf-8'),
        ContentType=content_type
    )

    return response(202, {
        'message': 'Document submitted for processing',
        'document_key': key,
        'bucket': DOCUMENTS_BUCKET,
        'status': 'PROCESSING'
    })


def get_function_calling_schema():
    """Return the function calling schema for LLM tool use integration."""
    return [
        {
            "name": "search_documentation",
            "description": "Search technical documentation using vector, keyword, or hybrid search with optional reranking",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query or question about AWS technical documentation"
                    },
                    "search_type": {
                        "type": "string",
                        "enum": ["vector", "keyword", "hybrid"],
                        "description": "Type of search: vector (semantic similarity), keyword (BM25), or hybrid (both combined)"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (1-20)",
                        "minimum": 1,
                        "maximum": 20
                    },
                    "rerank": {
                        "type": "boolean",
                        "description": "Whether to apply LLM-based reranking for improved relevance"
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "ingest_document",
            "description": "Ingest a new document into the RAG system for processing and indexing",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The document content to ingest"
                    },
                    "filename": {
                        "type": "string",
                        "description": "Name for the document file"
                    },
                    "content_type": {
                        "type": "string",
                        "enum": ["text/plain", "text/markdown", "application/pdf"],
                        "description": "MIME type of the document"
                    }
                },
                "required": ["content"]
            }
        }
    ]


def response(status_code, body):
    """Format API Gateway response."""
    return {
        'statusCode': status_code,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Headers': 'Content-Type,Authorization',
            'Access-Control-Allow-Methods': 'GET,POST,OPTIONS'
        },
        'body': json.dumps(body, default=str)
    }
