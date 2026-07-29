"""
Integration tests for the RAG system.
Tests the full flow: ingest -> process -> embed -> search
"""

import json
import boto3
import time
import sys


def get_stack_outputs(stack_name='rag-system'):
    """Get CloudFormation stack outputs."""
    cfn = boto3.client('cloudformation', region_name='us-east-1')
    response = cfn.describe_stacks(StackName=stack_name)
    outputs = {}
    for output in response['Stacks'][0].get('Outputs', []):
        outputs[output['OutputKey']] = output['OutputValue']
    return outputs


def test_health_check(api_endpoint):
    """Test the health check endpoint."""
    import requests
    response = requests.get(f"{api_endpoint}/health")
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'healthy'
    print("✅ Health check passed")
    return True


def test_document_ingestion(api_endpoint):
    """Test document ingestion via API."""
    import requests

    sample_doc = """
## Amazon S3 Overview

Amazon Simple Storage Service (Amazon S3) is an object storage service offering 
industry-leading scalability, data availability, security, and performance.

### Key Features

S3 provides 99.999999999% (11 9's) of data durability. It stores data as objects 
within buckets. An object consists of a file and optionally any metadata that 
describes that file.

### Bucket Configuration

To create a bucket, you specify a name and the AWS Region. Bucket names must be 
globally unique across all AWS accounts.

#### Versioning

You can enable versioning to keep multiple versions of an object in the same bucket.
This protects against accidental deletion and allows you to restore previous versions.

#### Encryption

Server-side encryption protects data at rest. You can use:
- SSE-S3: Amazon S3 managed keys
- SSE-KMS: AWS KMS managed keys
- SSE-C: Customer provided keys

### Access Control

You can control access to S3 using:
- IAM policies
- Bucket policies
- Access Control Lists (ACLs)
- S3 Access Points

### Performance

S3 automatically scales to high request rates. Your application can achieve at least 
3,500 PUT/COPY/POST/DELETE or 5,500 GET/HEAD requests per second per prefix.
"""

    response = requests.post(
        f"{api_endpoint}/ingest",
        json={
            "content": sample_doc,
            "filename": "s3-overview.md",
            "content_type": "text/markdown"
        }
    )

    assert response.status_code == 202
    data = response.json()
    assert data['status'] == 'PROCESSING'
    print(f"✅ Document ingestion started: {data['document_key']}")
    return True


def test_search(api_endpoint, wait_time=30):
    """Test search after document processing."""
    import requests

    print(f"⏳ Waiting {wait_time}s for document processing and indexing...")
    time.sleep(wait_time)

    # Test hybrid search
    response = requests.post(
        f"{api_endpoint}/search",
        json={
            "query": "How to enable S3 bucket versioning?",
            "search_type": "hybrid",
            "top_k": 5,
            "rerank": True
        }
    )

    if response.status_code == 200:
        data = response.json()
        print(f"✅ Hybrid search returned {data.get('result_count', 0)} results")
        if data.get('results'):
            print(f"   Top result: {data['results'][0].get('text', '')[:100]}...")
        return True
    else:
        print(f"⚠️  Search returned {response.status_code}: {response.text}")
        return False


def test_vector_search(api_endpoint):
    """Test pure vector search."""
    import requests

    response = requests.post(
        f"{api_endpoint}/search",
        json={
            "query": "S3 encryption methods",
            "search_type": "vector",
            "top_k": 3
        }
    )

    if response.status_code == 200:
        data = response.json()
        print(f"✅ Vector search returned {data.get('result_count', 0)} results")
        return True
    else:
        print(f"⚠️  Vector search returned {response.status_code}")
        return False


def test_keyword_search(api_endpoint):
    """Test pure keyword search."""
    import requests

    response = requests.post(
        f"{api_endpoint}/search",
        json={
            "query": "bucket versioning",
            "search_type": "keyword",
            "top_k": 3
        }
    )

    if response.status_code == 200:
        data = response.json()
        print(f"✅ Keyword search returned {data.get('result_count', 0)} results")
        return True
    else:
        print(f"⚠️  Keyword search returned {response.status_code}")
        return False


def run_all_tests():
    """Run all integration tests."""
    print("=" * 60)
    print("RAG System Integration Tests")
    print("=" * 60)

    try:
        outputs = get_stack_outputs()
    except Exception as e:
        print(f"❌ Cannot get stack outputs: {e}")
        print("Make sure the stack is deployed: sam deploy")
        sys.exit(1)

    api_endpoint = outputs.get('ApiEndpoint', '')
    if not api_endpoint:
        print("❌ No API endpoint found in stack outputs")
        sys.exit(1)

    print(f"\nAPI Endpoint: {api_endpoint}\n")

    results = []

    # Test 1: Health check
    results.append(("Health Check", test_health_check(api_endpoint)))

    # Test 2: Document ingestion
    results.append(("Document Ingestion", test_document_ingestion(api_endpoint)))

    # Test 3: Search (with wait for processing)
    results.append(("Hybrid Search", test_search(api_endpoint, wait_time=45)))

    # Test 4: Vector search
    results.append(("Vector Search", test_vector_search(api_endpoint)))

    # Test 5: Keyword search
    results.append(("Keyword Search", test_keyword_search(api_endpoint)))

    # Summary
    print("\n" + "=" * 60)
    print("Test Results Summary")
    print("=" * 60)
    passed = sum(1 for _, r in results if r)
    total = len(results)
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status} - {name}")
    print(f"\n{passed}/{total} tests passed")

    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
