"""
Phase 2: Embedding Generation and Optimization Lambda
Generates embeddings using Amazon Titan and Cohere models via Bedrock.
Supports batch processing for efficiency.
"""

import json
import os
import boto3
import time

s3_client = boto3.client('s3')
bedrock_runtime = boto3.client('bedrock-runtime')

CHUNKS_BUCKET = os.environ.get('CHUNKS_BUCKET', '')
OPENSEARCH_ENDPOINT = os.environ.get('OPENSEARCH_ENDPOINT', '')
REGION = os.environ.get('REGION', 'us-east-1')


def lambda_handler(event, context):
    """Generate embeddings for document chunks stored in S3."""
    try:
        # Get the chunk file from S3 event
        record = event['Records'][0]
        bucket = record['s3']['bucket']['name']
        key = record['s3']['object']['key']

        print(f"Generating embeddings for: s3://{bucket}/{key}")

        # Download the chunk
        response = s3_client.get_object(Bucket=bucket, Key=key)
        chunk_data = json.loads(response['Body'].read().decode('utf-8'))

        text = chunk_data['text']
        chunk_id = chunk_data['chunk_id']
        document_id = chunk_data['document_id']

        # Generate embeddings with Titan
        titan_embedding = generate_titan_embedding(text)

        # Generate embeddings with Cohere
        cohere_embedding = generate_cohere_embedding(text)

        # Store embeddings
        embedding_data = {
            'chunk_id': chunk_id,
            'document_id': document_id,
            'text': text,
            'metadata': chunk_data.get('metadata', {}),
            'embeddings': {
                'titan': {
                    'model': 'amazon.titan-embed-text-v2:0',
                    'vector': titan_embedding,
                    'dimension': len(titan_embedding)
                },
                'cohere': {
                    'model': 'cohere.embed-english-v3',
                    'vector': cohere_embedding,
                    'dimension': len(cohere_embedding)
                }
            }
        }

        # Store to S3
        s3_client.put_object(
            Bucket=CHUNKS_BUCKET,
            Key=f"embeddings/{document_id}/{chunk_id}.json",
            Body=json.dumps(embedding_data),
            ContentType='application/json'
        )

        # Index into OpenSearch Serverless
        if OPENSEARCH_ENDPOINT:
            index_to_opensearch(chunk_id, document_id, text,
                                chunk_data.get('metadata', {}),
                                titan_embedding)

        print(f"Embeddings generated for chunk: {chunk_id}")
        return {
            'statusCode': 200,
            'body': json.dumps({
                'chunk_id': chunk_id,
                'titan_dimension': len(titan_embedding),
                'cohere_dimension': len(cohere_embedding),
                'status': 'indexed'
            })
        }

    except Exception as e:
        print(f"Error generating embeddings: {str(e)}")
        raise


def generate_titan_embedding(text):
    """Generate embedding using Amazon Titan Text Embeddings V2."""
    response = bedrock_runtime.invoke_model(
        modelId='amazon.titan-embed-text-v2:0',
        contentType='application/json',
        accept='application/json',
        body=json.dumps({
            'inputText': text[:8192],  # Titan V2 supports up to 8192 tokens
            'dimensions': 1024,
            'normalize': True
        })
    )
    result = json.loads(response['body'].read())
    return result['embedding']


def generate_cohere_embedding(text):
    """Generate embedding using Cohere Embed English v3."""
    try:
        response = bedrock_runtime.invoke_model(
            modelId='cohere.embed-english-v3',
            contentType='application/json',
            accept='application/json',
            body=json.dumps({
                'texts': [text[:2048]],
                'input_type': 'search_document',
                'truncate': 'END'
            })
        )
        result = json.loads(response['body'].read())
        return result['embeddings'][0]
    except Exception as e:
        print(f"Cohere embedding failed, using Titan only: {str(e)}")
        return []


def batch_generate_embeddings(chunks, model_id='amazon.titan-embed-text-v2:0', batch_size=20):
    """Generate embeddings in batches for efficiency."""
    all_embeddings = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        if model_id.startswith('amazon.titan'):
            # Titan processes one at a time
            batch_embeddings = []
            for text in batch:
                embedding = generate_titan_embedding(text)
                batch_embeddings.append(embedding)
                time.sleep(0.1)  # Rate limiting

        elif model_id.startswith('cohere'):
            # Cohere can process batches natively
            try:
                response = bedrock_runtime.invoke_model(
                    modelId=model_id,
                    contentType='application/json',
                    accept='application/json',
                    body=json.dumps({
                        'texts': batch,
                        'input_type': 'search_document',
                        'truncate': 'END'
                    })
                )
                result = json.loads(response['body'].read())
                batch_embeddings = result['embeddings']
            except Exception as e:
                print(f"Batch Cohere failed: {str(e)}")
                batch_embeddings = [generate_titan_embedding(t) for t in batch]
        else:
            batch_embeddings = [generate_titan_embedding(t) for t in batch]

        all_embeddings.extend(batch_embeddings)
        print(f"Processed batch {i // batch_size + 1}, total: {len(all_embeddings)}")

    return all_embeddings


def index_to_opensearch(chunk_id, document_id, text, metadata, embedding):
    """Index a document chunk with its embedding into OpenSearch Serverless."""
    from opensearchpy import OpenSearch, RequestsHttpConnection
    from requests_aws4auth import AWS4Auth

    credentials = boto3.Session().get_credentials()
    awsauth = AWS4Auth(
        credentials.access_key,
        credentials.secret_key,
        REGION,
        'aoss',
        session_token=credentials.token
    )

    client = OpenSearch(
        hosts=[{'host': OPENSEARCH_ENDPOINT.replace('https://', ''), 'port': 443}],
        http_auth=awsauth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=30
    )

    document = {
        'text': text,
        'document_id': document_id,
        'chunk_id': chunk_id,
        'metadata': metadata,
        'vector_embedding': embedding
    }

    try:
        client.index(
            index='technical-documentation',
            body=document
        )
    except Exception as e:
        print(f"OpenSearch indexing failed: {str(e)}")
        # Store for retry
        s3_client.put_object(
            Bucket=CHUNKS_BUCKET,
            Key=f"failed_index/{chunk_id}.json",
            Body=json.dumps(document),
            ContentType='application/json'
        )
