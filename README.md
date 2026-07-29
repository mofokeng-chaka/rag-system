# Multi-Phase RAG System

A production-ready Retrieval-Augmented Generation (RAG) system built on AWS, featuring document processing, embedding generation, vector search, hybrid search with reranking, intelligent query processing, and a unified API layer.

## Architecture Overview

```mermaid
flowchart TB
    subgraph "Phase 6: API Layer"
        API[API Gateway]
        APILambda[API Lambda]
    end

    subgraph "Phase 1: Document Processing"
        S3Upload[S3 Documents Bucket]
        DocProcessor[Document Processor Lambda]
        S3Chunks[S3 Chunks Bucket]
    end

    subgraph "Phase 2: Embedding Generation"
        EmbedLambda[Embedding Generator Lambda]
        Titan[Amazon Titan Embed V2]
        Cohere[Cohere Embed English V3]
    end

    subgraph "Phase 3: Vector Store"
        OpenSearch[OpenSearch Serverless]
    end

    subgraph "Phase 4: Search"
        SearchLambda[Search Lambda]
        VectorSearch[Vector Search]
        KeywordSearch[Keyword Search]
        HybridSearch[Hybrid Search]
        Reranker[Claude Reranker]
    end

    subgraph "Phase 5: Query Processing"
        StepFn[Step Functions]
        QueryLambda[Query Processor Lambda]
        Expand[Query Expansion]
        Decompose[Query Decomposition]
        Aggregate[Result Aggregation]
    end

    %% Flow connections
    API --> APILambda
    APILambda --> SearchLambda
    APILambda --> StepFn
    APILambda --> S3Upload

    S3Upload -->|S3 Event| DocProcessor
    DocProcessor --> S3Chunks

    S3Chunks -->|S3 Event| EmbedLambda
    EmbedLambda --> Titan
    EmbedLambda --> Cohere
    EmbedLambda --> OpenSearch

    SearchLambda --> VectorSearch
    SearchLambda --> KeywordSearch
    SearchLambda --> HybridSearch
    SearchLambda --> Reranker
    VectorSearch --> OpenSearch
    KeywordSearch --> OpenSearch
    HybridSearch --> OpenSearch

    StepFn --> QueryLambda
    QueryLambda --> Expand
    QueryLambda --> Decompose
    QueryLambda --> Aggregate
    StepFn --> SearchLambda
```

## Data Flow

```mermaid
sequenceDiagram
    participant User
    participant API as API Gateway
    participant DocProc as Document Processor
    participant S3 as S3 Buckets
    participant Embed as Embedding Generator
    participant Bedrock as Amazon Bedrock
    participant OS as OpenSearch Serverless
    participant Search as Search Lambda
    participant QP as Query Processor

    Note over User, QP: Document Ingestion Flow
    User->>API: POST /ingest (document)
    API->>S3: Store in uploads/
    S3->>DocProc: S3 Event trigger
    DocProc->>DocProc: Apply 3 chunking strategies
    DocProc->>S3: Store chunks
    S3->>Embed: S3 Event trigger
    Embed->>Bedrock: Generate embeddings (Titan + Cohere)
    Embed->>OS: Index chunks + embeddings

    Note over User, QP: Search Flow
    User->>API: POST /search (query)
    API->>Search: Invoke search
    Search->>Bedrock: Generate query embedding
    Search->>OS: Hybrid search (vector + keyword)
    Search->>Bedrock: Rerank results (Claude)
    Search-->>API: Ranked results
    API-->>User: JSON response

    Note over User, QP: Complex Query Flow
    User->>API: POST /search (complex query, use_workflow=true)
    API->>QP: Start Step Functions
    QP->>Bedrock: Analyze complexity
    QP->>Bedrock: Decompose into sub-queries
    QP->>Search: Search each sub-query
    QP->>QP: Aggregate results
    QP->>Search: Final reranking
    QP-->>API: Aggregated results
    API-->>User: JSON response
```

## Step Functions Workflow

```mermaid
stateDiagram-v2
    [*] --> AnalyzeQueryComplexity
    AnalyzeQueryComplexity --> ComplexityChoice

    state ComplexityChoice <<choice>>
    ComplexityChoice --> DecomposeQuery: isComplex = true
    ComplexityChoice --> ExpandQuery: isComplex = false

    DecomposeQuery --> ProcessSubQueries
    ProcessSubQueries --> AggregateResults
    AggregateResults --> FinalRerank

    ExpandQuery --> SearchWithExpandedQueries

    FinalRerank --> [*]
    SearchWithExpandedQueries --> [*]
```

## Project Structure

```
rag-system/
├── template.yaml                    # SAM/CloudFormation template
├── samconfig.toml                   # SAM deployment config
├── src/
│   ├── document_processor/          # Phase 1: Document chunking
│   │   └── handler.py
│   ├── embedding_generator/         # Phase 2: Embedding generation
│   │   └── handler.py
│   ├── vector_store/                # Phase 3: OpenSearch management
│   │   └── opensearch_manager.py
│   ├── search/                      # Phase 4: Hybrid search + reranking
│   │   └── handler.py
│   ├── query_processor/             # Phase 5: Query processing
│   │   ├── handler.py
│   │   └── state_machine.asl.json
│   ├── api/                         # Phase 6: API integration
│   │   └── handler.py
│   └── shared_layer/                # Shared dependencies
│       └── requirements.txt
├── evaluation/                      # Evaluation framework
│   └── metrics.py
├── tests/                           # Integration tests
│   └── test_system.py
└── docs/                            # Documentation
    └── sample_document.md
```

## Deployment

### Prerequisites

- AWS CLI configured with appropriate credentials
- SAM CLI installed (`pip install aws-sam-cli`)
- Python 3.11+
- Access to Amazon Bedrock models (Titan Embeddings, Claude)

### Deploy

```bash
# Build the SAM application
sam build

# Deploy to AWS
sam deploy

# Or deploy with guided prompts
sam deploy --guided
```

### Environment

The stack deploys to `us-east-1` by default with:
- 2 S3 buckets (documents + chunks)
- OpenSearch Serverless collection (vector search)
- 5 Lambda functions
- API Gateway (REST)
- Step Functions state machine
- IAM roles and policies

## API Usage

### Health Check
```bash
curl https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/health
```

### Ingest a Document
```bash
curl -X POST https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Your document text here...",
    "filename": "my-document.txt"
  }'
```

### Search
```bash
curl -X POST https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How to configure S3 bucket encryption?",
    "search_type": "hybrid",
    "top_k": 5,
    "rerank": true
  }'
```

### Complex Query (Step Functions)
```bash
curl -X POST https://<api-id>.execute-api.us-east-1.amazonaws.com/dev/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compare ECS and EKS for microservices, including cost and scaling",
    "use_workflow": true
  }'
```

## Chunking Strategies

| Strategy | Best For | Chunk Size |
|----------|----------|------------|
| Fixed-size | Uniform documents, general use | 1000 chars + 100 overlap |
| Hierarchical | Structured docs with headers | Based on ## and ### sections |
| Semantic | Complex documents, topic changes | Model-determined boundaries |

## Search Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| `vector` | Cosine similarity on embeddings | Semantic/conceptual queries |
| `keyword` | BM25 text matching | Exact terms, error codes |
| `hybrid` | 75% vector + 25% keyword | General purpose (default) |

## Evaluation Metrics

- **Precision@K**: Fraction of retrieved docs that are relevant
- **Recall@K**: Fraction of relevant docs that are retrieved
- **MRR**: Mean Reciprocal Rank of first relevant result
- **NDCG@K**: Normalized Discounted Cumulative Gain
- **F1**: Harmonic mean of precision and recall

## Cost Considerations

| Resource | Estimated Monthly Cost |
|----------|----------------------|
| OpenSearch Serverless (2 OCU min) | ~$175 |
| Lambda functions | ~$5-20 (usage dependent) |
| S3 storage | ~$1-5 |
| Bedrock API calls | ~$10-50 (usage dependent) |
| Step Functions | ~$1-5 |
| API Gateway | ~$3-10 |

**Total estimated**: ~$200-265/month for dev workload

## Cleanup

```bash
sam delete --stack-name rag-system
```

## License

MIT
