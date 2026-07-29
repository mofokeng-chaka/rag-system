"""
Phase 5: Query Processing System
Implements query expansion, decomposition, and complexity analysis.
Works with Step Functions for orchestration.
"""

import json
import os
import boto3

bedrock_runtime = boto3.client('bedrock-runtime')
REGION = os.environ.get('REGION', 'us-east-1')


def lambda_handler(event, context):
    """Route query processing tasks based on the action field."""
    try:
        # Parse input
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        else:
            body = event

        action = body.get('action', 'analyze')
        query = body.get('query', '')

        if not query:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': 'Query is required'})
            }

        # Route to appropriate handler
        if action == 'analyze':
            result = analyze_query_complexity(query)
        elif action == 'expand':
            result = expand_query(query)
        elif action == 'decompose':
            result = decompose_complex_query(query)
        elif action == 'aggregate':
            sub_results = body.get('subQueryResults', [])
            decomposition = body.get('decomposition', {})
            result = aggregate_results(query, sub_results, decomposition)
        else:
            return {
                'statusCode': 400,
                'body': json.dumps({'error': f'Unknown action: {action}'})
            }

        return {
            'statusCode': 200,
            'body': json.dumps(result)
        }

    except Exception as e:
        print(f"Query processing error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }


def analyze_query_complexity(query_text):
    """Determine if a query is simple or complex and needs decomposition."""
    response = bedrock_runtime.invoke_model(
        modelId="anthropic.claude-3-haiku-20240307-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Analyze this query and determine if it's simple or complex. "
                        f"A complex query has multiple parts, requires information from "
                        f"different topics, or involves comparison/analysis.\n\n"
                        f"Query: \"{query_text}\"\n\n"
                        f"Return ONLY a JSON object with:\n"
                        f"- \"isComplex\": boolean\n"
                        f"- \"reasoning\": brief explanation\n"
                        f"- \"estimated_sub_queries\": number of sub-queries needed"
                    )
                }
            ]
        })
    )

    result = json.loads(response['body'].read())
    analysis = json.loads(result['content'][0]['text'])
    analysis['original_query'] = query_text
    return analysis


def expand_query(query_text):
    """Use Bedrock to expand a query with alternative phrasings and relevant terms."""
    response = bedrock_runtime.invoke_model(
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
                        f"Given this technical query about AWS services:\n"
                        f"\"{query_text}\"\n\n"
                        f"Generate 3-5 alternative ways to phrase this query "
                        f"that would help in a search system.\n"
                        f"Include relevant AWS terminology, service names, "
                        f"and technical concepts.\n"
                        f"Format your response as a JSON array of strings "
                        f"with no additional text."
                    )
                }
            ]
        })
    )

    result = json.loads(response['body'].read())
    try:
        expanded_queries = json.loads(result['content'][0]['text'])
    except json.JSONDecodeError:
        expanded_queries = [query_text]

    # Add the original query at the beginning
    expanded_queries.insert(0, query_text)
    return {
        'original_query': query_text,
        'expanded_queries': expanded_queries
    }


def decompose_complex_query(query_text):
    """Break down a complex query into simpler sub-queries."""
    response = bedrock_runtime.invoke_model(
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
                        f"Break down this complex technical query into simpler "
                        f"sub-queries that can be answered independently:\n"
                        f"\"{query_text}\"\n\n"
                        f"Format your response as a JSON object with:\n"
                        f"1. \"sub_queries\": an array of simpler questions\n"
                        f"2. \"reasoning\": explanation of how these sub-queries "
                        f"relate to the original question\n\n"
                        f"Return only the JSON with no additional text."
                    )
                }
            ]
        })
    )

    result = json.loads(response['body'].read())
    try:
        decomposition = json.loads(result['content'][0]['text'])
    except json.JSONDecodeError:
        decomposition = {
            'sub_queries': [query_text],
            'reasoning': 'Query could not be decomposed'
        }

    decomposition['original_query'] = query_text
    return decomposition


def aggregate_results(original_query, sub_query_results, decomposition):
    """Aggregate results from multiple sub-queries into a coherent response."""
    # Collect all unique chunks from sub-query results
    all_chunks = []
    seen_ids = set()

    for sub_result in sub_query_results:
        results = sub_result if isinstance(sub_result, list) else sub_result.get('results', [])
        for result in results:
            chunk_id = result.get('chunk_id', '')
            if chunk_id and chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(result)

    # Score chunks by frequency across sub-queries and relevance
    chunk_scores = {}
    for sub_result in sub_query_results:
        results = sub_result if isinstance(sub_result, list) else sub_result.get('results', [])
        for result in results:
            chunk_id = result.get('chunk_id', '')
            if chunk_id:
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0) + 1

    # Sort by aggregate score
    sorted_chunks = sorted(
        all_chunks,
        key=lambda x: chunk_scores.get(x.get('chunk_id', ''), 0),
        reverse=True
    )

    return {
        'original_query': original_query,
        'decomposition': decomposition,
        'total_unique_chunks': len(sorted_chunks),
        'results': sorted_chunks[:10]
    }
