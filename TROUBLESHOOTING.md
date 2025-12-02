# Troubleshooting Guide

## Common Issues and Solutions

### 1. 500 Internal Server Error on Query Endpoint

**Symptoms:**
- Health check passes
- Query endpoint returns 500 error
- Response time is short (2-3 seconds)

**Diagnosis Steps:**

1. **Check Docker logs:**
   ```bash
   # Find container ID
   docker ps
   
   # View recent logs
   docker logs <CONTAINER_ID> --tail 100
   
   # Follow logs in real-time
   docker logs -f <CONTAINER_ID>
   ```

2. **Check API logs:**
   The error should be logged with full traceback. Look for:
   - Azure OpenAI authentication errors
   - Missing environment variables
   - Import errors
   - Configuration issues

**Common Causes:**

#### A. Azure OpenAI Configuration Issues

**Error:** `ValueError: AZURE_OPENAI_API_KEY is not set` or similar

**Solution:**
- Verify all environment variables are set correctly:
  ```bash
  docker exec <CONTAINER_ID> env | grep AZURE_OPENAI
  ```
- Check that the endpoint is the base URL (not full API path)
- Ensure deployment name matches your Azure deployment

#### B. Missing Dependencies

**Error:** `ModuleNotFoundError` or `ImportError`

**Solution:**
- Rebuild the Docker image:
  ```bash
  docker build -t deep-rag-api .
  ```
- Check that all dependencies are in `requirements.txt`

#### C. Vector Store Issues

**Error:** Issues loading or accessing vector store

**Solution:**
- Ensure vector store is mounted or generated:
  ```bash
  docker run ... -v $(pwd)/vector_store:/app/vector_store ...
  ```
- Regenerate embeddings if needed:
  ```bash
  python scripts/generate_embeddings.py
  ```

#### D. LLM/Embedding Provider Issues

**Error:** Connection errors or authentication failures

**Solution:**
- Verify Azure OpenAI credentials are correct
- Check API endpoint format (base URL only)
- Ensure deployment exists and is accessible
- Test credentials outside Docker:
  ```python
  from langchain_openai import AzureChatOpenAI
  llm = AzureChatOpenAI(
      azure_deployment="your-deployment",
      azure_endpoint="https://your-endpoint.openai.azure.com/",
      api_version="2025-01-01-preview",
      api_key="your-key"
  )
  print(llm.invoke("test"))
  ```

### 2. Service Not Ready (503 Error)

**Symptoms:**
- Health endpoint shows `status: "unhealthy"`
- Query endpoint returns 503

**Solution:**
- Check the health endpoint for error details:
  ```bash
  curl http://localhost:8000/health | jq
  ```
- Look at the `error` field in the response
- Common issues:
  - Missing documents in `/app/data`
  - Failed to load embeddings
  - Vector store not found

### 3. FAISS Dimension Mismatch (AssertionError)

**Symptoms:**
- Error: `AssertionError` in FAISS search
- Error message: `assert d == self.d`
- Service initializes successfully but queries fail

**Cause:**
The vector store was created with a different embedding model than the one currently configured. Different embedding models produce vectors of different dimensions.

**Solution:**

1. **Regenerate embeddings with the correct model:**
   ```bash
   # Inside container
   docker exec <CONTAINER_ID> python -c "
   import sys
   sys.path.insert(0, '/app')
   from src.config import get_config
   from src.embedding_pipeline import load_or_generate_embeddings
   config = get_config()
   config['embedding_provider'] = 'azure_openai'
   config['embedding_model'] = 'text-embedding-3-small'
   vector_store = load_or_generate_embeddings(config, force_regenerate=True)
   print('✓ Embeddings regenerated')
   "
   ```

2. **Or delete and let it regenerate:**
   ```bash
   docker exec <CONTAINER_ID> rm -rf /app/vector_store/embeddings
   # Next query will auto-regenerate with current embedding model
   ```

3. **Or regenerate locally:**
   ```bash
   python scripts/generate_embeddings.py \
     --embedding-provider azure_openai \
     --embedding-model text-embedding-3-small \
     --force
   ```

**Prevention:**
- Always use the same embedding model for creating and using the vector store
- Check metadata before loading: `get_vector_store_info()` shows which model was used
- Set `EMBEDDING_PROVIDER` and `EMBEDDING_MODEL` environment variables consistently

### 4. Documents Not Found

**Symptoms:**
- Error: `No documents found in /app/data`
- Health check shows initialization error

**Solution:**
- Mount the data folder when running Docker:
  ```bash
  docker run ... -v $(pwd)/data:/app/data ...
  ```
- Or remove `data/` from `.dockerignore` and rebuild

### 5. Slow Query Processing

**Symptoms:**
- Queries take a very long time (>60 seconds)
- Timeout errors

**Possible Causes:**
- Large document collection
- Complex queries requiring many reasoning steps
- Network latency to Azure OpenAI

**Solution:**
- Reduce `max_steps` in query request
- Optimize document chunking
- Check network connectivity
- Consider using a faster LLM model

### 6. Streaming Endpoint Issues

**Symptoms:**
- Streaming endpoint returns 500
- No events received
- Connection drops

**Solution:**
- Check that the service is ready
- Verify SSE client is properly configured
- Check Docker logs for streaming errors
- Ensure proper error handling in streaming generator

## Debugging Tips

### Enable Verbose Logging

Set log level to DEBUG:
```bash
docker run ... -e LOG_LEVEL=DEBUG ...
```

### Test Components Individually

1. **Test Azure OpenAI connection:**
   ```python
   from langchain_openai import AzureChatOpenAI
   llm = AzureChatOpenAI(...)
   print(llm.invoke("Hello"))
   ```

2. **Test embeddings:**
   ```python
   from src.embeddings import create_embedding_function
   from src.config import get_config
   config = get_config()
   emb = create_embedding_function(config)
   print(emb.embed_query("test"))
   ```

3. **Test document loading:**
   ```python
   from src.document_loader import load_documents_from_data_folder
   docs = load_documents_from_data_folder("data")
   print(f"Loaded {len(docs)} documents")
   ```

### Check Environment Variables

```bash
# Inside container
docker exec <CONTAINER_ID> env | sort

# Verify specific variables
docker exec <CONTAINER_ID> printenv AZURE_OPENAI_API_KEY
docker exec <CONTAINER_ID> printenv AZURE_OPENAI_ENDPOINT
```

### Inspect Container Filesystem

```bash
# Check if data folder exists and has files
docker exec <CONTAINER_ID> ls -la /app/data

# Check vector store
docker exec <CONTAINER_ID> ls -la /app/vector_store

# Check Python path
docker exec <CONTAINER_ID> python -c "import sys; print(sys.path)"
```

## Getting Help

If you're still experiencing issues:

1. **Collect logs:**
   ```bash
   docker logs <CONTAINER_ID> > docker_logs.txt 2>&1
   ```

2. **Check health endpoint:**
   ```bash
   curl http://localhost:8000/health | jq > health_check.json
   ```

3. **Test with minimal query:**
   ```bash
   curl -X POST http://localhost:8000/api/v1/query \
     -H "Content-Type: application/json" \
     -d '{"question": "test"}' \
     -v
   ```

4. **Include in bug report:**
   - Docker logs
   - Health check response
   - Environment variables (redact sensitive data)
   - Error messages
   - Steps to reproduce

