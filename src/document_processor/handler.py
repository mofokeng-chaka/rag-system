"""
Phase 1: Document Processing and Segmentation Lambda
Implements three chunking strategies:
1. Fixed-size chunking with overlap
2. Hierarchical chunking based on document structure
3. Semantic chunking using Amazon Bedrock
"""

import json
import os
import re
import uuid
import boto3
from urllib.parse import unquote_plus

s3_client = boto3.client('s3')
bedrock_client = boto3.client('bedrock-runtime')

CHUNKS_BUCKET = os.environ.get('CHUNKS_BUCKET', '')
DOCUMENTS_BUCKET = os.environ.get('DOCUMENTS_BUCKET', '')


def lambda_handler(event, context):
    """Process uploaded documents and apply chunking strategies."""
    try:
        # Get the uploaded file details from S3 event
        record = event['Records'][0]
        bucket = record['s3']['bucket']['name']
        key = unquote_plus(record['s3']['object']['key'])

        print(f"Processing document: s3://{bucket}/{key}")

        # Download the document
        response = s3_client.get_object(Bucket=bucket, Key=key)
        text = response['Body'].read().decode('utf-8')

        # Generate document ID
        document_id = str(uuid.uuid4())
        filename = key.split('/')[-1]

        # Apply all three chunking strategies
        results = {}

        # Strategy 1: Fixed-size chunking
        fixed_chunks = fixed_size_chunking(text)
        results['fixed_size'] = store_chunks(
            document_id, filename, fixed_chunks, 'fixed_size'
        )

        # Strategy 2: Hierarchical chunking
        hierarchical_chunks = hierarchical_chunking(text)
        results['hierarchical'] = store_chunks(
            document_id, filename, hierarchical_chunks, 'hierarchical'
        )

        # Strategy 3: Semantic chunking
        semantic_chunks = semantic_chunking(text, bedrock_client)
        results['semantic'] = store_chunks(
            document_id, filename, semantic_chunks, 'semantic'
        )

        # Store processing metadata
        metadata = {
            'document_id': document_id,
            'source_key': key,
            'filename': filename,
            'text_length': len(text),
            'chunk_counts': {
                'fixed_size': len(fixed_chunks),
                'hierarchical': len(hierarchical_chunks),
                'semantic': len(semantic_chunks)
            },
            'status': 'processed'
        }

        s3_client.put_object(
            Bucket=CHUNKS_BUCKET,
            Key=f"metadata/{document_id}.json",
            Body=json.dumps(metadata),
            ContentType='application/json'
        )

        print(f"Document processed successfully: {document_id}")
        return {
            'statusCode': 200,
            'body': json.dumps(metadata)
        }

    except Exception as e:
        print(f"Error processing document: {str(e)}")
        raise


# ============ Strategy 1: Fixed-size chunking with overlap ============
def fixed_size_chunking(text, chunk_size=1000, overlap=100):
    """Split text into fixed-size chunks with overlap, breaking at sentence boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Find a good breaking point (end of sentence)
        if end < len(text):
            for i in range(end - 1, max(start + chunk_size // 2, start), -1):
                if text[i] in ['.', '?', '!'] and i + 1 < len(text) and text[i + 1] == ' ':
                    end = i + 1
                    break
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                'text': chunk_text,
                'metadata': {
                    'strategy': 'fixed_size',
                    'start_pos': start,
                    'end_pos': end,
                    'chunk_size': chunk_size,
                    'overlap': overlap
                }
            })
        start = end - overlap if end < len(text) else len(text)
    return chunks


# ============ Strategy 2: Hierarchical chunking ============
def hierarchical_chunking(text):
    """Split text based on document structure (headers/sections)."""
    sections = re.split(r'\n## ', text)
    chunks = []

    for section in sections:
        if not section.strip():
            continue

        # Add section as a chunk with metadata
        section_title = section.split('\n')[0].strip()
        section_text = section.strip()

        chunks.append({
            'text': section_text,
            'metadata': {
                'strategy': 'hierarchical',
                'level': 'section',
                'title': section_title
            }
        })

        # Split into subsections
        subsections = re.split(r'\n### ', section)
        for i, subsection in enumerate(subsections):
            if i == 0 or not subsection.strip():
                continue

            subsection_title = subsection.split('\n')[0].strip()
            chunks.append({
                'text': subsection.strip(),
                'metadata': {
                    'strategy': 'hierarchical',
                    'level': 'subsection',
                    'title': subsection_title,
                    'parent_section': section_title
                }
            })

    # If no headers found, fall back to paragraph-based chunking
    if not chunks:
        paragraphs = text.split('\n\n')
        for i, para in enumerate(paragraphs):
            if para.strip():
                chunks.append({
                    'text': para.strip(),
                    'metadata': {
                        'strategy': 'hierarchical',
                        'level': 'paragraph',
                        'title': f'Paragraph {i + 1}'
                    }
                })

    return chunks


# ============ Strategy 3: Semantic chunking using Bedrock ============
def semantic_chunking(text, bedrock_client):
    """Use Amazon Bedrock to identify semantic boundaries in text."""
    # Process text in manageable segments (4000 chars for Titan)
    max_input_length = 4000
    all_chunks = []

    # Split into segments for processing
    segments = []
    for i in range(0, len(text), max_input_length):
        segment = text[i:i + max_input_length]
        segments.append(segment)

    for segment_idx, segment in enumerate(segments):
        try:
            response = bedrock_client.invoke_model(
                modelId="amazon.nova-lite-v1:0",
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "text": (
                                        "Split the following text into coherent semantic chunks. "
                                        "Each chunk should contain a complete thought or topic. "
                                        "Return the chunks separated by '|||CHUNK_BOUNDARY|||'.\n\n"
                                        f"{segment}"
                                    )
                                }
                            ]
                        }
                    ],
                    "inferenceConfig": {
                        "maxNewTokens": 4096,
                        "temperature": 0,
                        "topP": 0.9
                    }
                })
            )

            result = json.loads(response['body'].read())
            output_text = result.get('output', {}).get('message', {}).get('content', [{}])[0].get('text', segment)

            # Parse chunk boundaries from the model output
            raw_chunks = output_text.split('|||CHUNK_BOUNDARY|||')

            for i, chunk_text in enumerate(raw_chunks):
                chunk_text = chunk_text.strip()
                if chunk_text:
                    all_chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'strategy': 'semantic',
                            'segment_index': segment_idx,
                            'chunk_index': i,
                            'level': 'semantic_unit'
                        }
                    })

        except Exception as e:
            print(f"Semantic chunking failed for segment {segment_idx}: {str(e)}")
            # Fallback: use the segment as a single chunk
            all_chunks.append({
                'text': segment.strip(),
                'metadata': {
                    'strategy': 'semantic',
                    'segment_index': segment_idx,
                    'chunk_index': 0,
                    'level': 'fallback',
                    'error': str(e)
                }
            })

    return all_chunks


# ============ Helper: Store chunks to S3 ============
def store_chunks(document_id, filename, chunks, strategy):
    """Store processed chunks to S3."""
    chunk_ids = []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{document_id}_{strategy}_{i:04d}"
        chunk_data = {
            'chunk_id': chunk_id,
            'document_id': document_id,
            'source_file': filename,
            'text': chunk['text'],
            'metadata': chunk.get('metadata', {}),
            'index': i
        }

        s3_client.put_object(
            Bucket=CHUNKS_BUCKET,
            Key=f"chunks/{strategy}/{document_id}/{chunk_id}.json",
            Body=json.dumps(chunk_data),
            ContentType='application/json'
        )
        chunk_ids.append(chunk_id)

    return chunk_ids
