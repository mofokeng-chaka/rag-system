## Amazon S3 Overview

Amazon Simple Storage Service (Amazon S3) is an object storage service offering industry-leading scalability, data availability, security, and performance.

### Key Features

S3 provides 99.999999999% (11 9's) of data durability. It stores data as objects within buckets. An object consists of a file and optionally any metadata that describes that file.

### Bucket Configuration

To create a bucket, you specify a name and the AWS Region. Bucket names must be globally unique across all AWS accounts.

#### Versioning

You can enable versioning to keep multiple versions of an object in the same bucket. This protects against accidental deletion and allows you to restore previous versions.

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

S3 automatically scales to high request rates. Your application can achieve at least 3,500 PUT/COPY/POST/DELETE or 5,500 GET/HEAD requests per second per prefix.

## AWS Lambda Overview

AWS Lambda is a serverless compute service that lets you run code without provisioning or managing servers. Lambda runs your code on a high-availability compute infrastructure.

### How Lambda Works

You organize your code into Lambda functions. The Lambda service runs your function only when needed and scales automatically. You only pay for the compute time that you consume.

### Configuration

Key configuration options include:
- Memory: 128 MB to 10,240 MB
- Timeout: Up to 15 minutes
- Environment variables
- VPC configuration
- Layers for shared code

### Triggers

Lambda can be triggered by:
- API Gateway
- S3 events
- DynamoDB Streams
- SNS/SQS
- CloudWatch Events
- Step Functions

### Best Practices

- Keep functions small and focused
- Use environment variables for configuration
- Minimize cold start time
- Use provisioned concurrency for latency-sensitive workloads
- Implement proper error handling and retries
