# Rage Against The Machin RAG

## Table of Content

- Description
- Instruction
- System Architecture
- Chunking Strategy
- Retrieval Method
- Ressources

## Description

Rage Against The Machine is a RAG discovery implementation project from 42 School. We had to implement a Retrieved Augmented Generation pipeline on the Open Ai vllm corpus for Markdown an Python files. The return Answered is produced by Qwen0.6b.

### Features

- Incremental Index and files versionning tracking
- SQLite database for better Indexing, faster retrieval, versionning and memory performance
- Caching system

## Instruction

### Dependencies

- fire 
- flake8
- mypy
- pydantic
- tqdm

### Installation

The repository contain a 'uv.lock' file to simplify to simplify the installation to one command:
```bash
uv sync
```

## System Architecture

### SQLite Database

An SQLite database is implemented in this project. This data base is required to optimize data storing and data acquisition due to high number of chunks created during the corpus Indexing and also for better file versionning.

The database contain multiple tables:
- **Files table**: containing the path to the file, hased content signature, timestamp metadata. This table is used for files versionning.
- **Chunks table**: Containing all of the chunks, their metadata(id, lengths, number of tokens...) used to reconstruct the chunks and for BM25 calculation.
- **Chunk_tokens table**: Table containing every notable tokens, their associated chunks and some stats for faster BM25 calculation (token frequency into a chunk)
- **token_stats table**: Corresponding of the token frequency into the whole chunks
- **index_metadata table**: Table containing the number of chunks and the total tokens lengths for faster BM25 calculation.
- **database_metadata table**: Contain database metadata to verify the version of the database for the cached data.

All of this table are used for improve the performance of the BM25 calculation and chunks retrieving. BM25 can quickly be calculated using the chunks, tokens, tokens_stats metadata without reconstructing the whole BM25. 
High number of random query to the database can slow and erase the performance gains of this feature, so most of query are batched together into big query to preserve the performance of database access.

### File versioning

The file versioning feature has been added by storing the files metadata into the database. Each file during the first Indexing have their content hashed using SHA-256, and their metadata (last modification timestamp) store into the database. 
If a file has their timestamp modified, the RAG will hash the content of the file and compare the resulting signature with the stored value. If hashed signature are identical then the stored modified timestamp is updated otherwise it means that the content has change so the stored chunks corresponding to this file can be outdate. 
To fix this, the RAG will retrieve the corresponding file chunks and replace them by the new generated chunks. 

This feature is not launched automatically at each search due to project requirement. To register the new data, a new Indexing command must be launch by the user. In real RAG production, a system that periodically check the last Indexing date can automatize this auto updating system, depending of the document nature and company activity, this system could be set every day/weeks or month.

This feature increase by a lot the first Indexing time (about ~2-3min) but after that the Indexing updates can takes just a few seconds (10-20 sec) depending of the  number of file to update.

### Caching System

RAG Project contain a caching system for faster common question retrieving and to diminish the query to the database. This caching systems works by storing the MinimalSearchResult into a JSON file, the json filename is hashed user query using SHA-256 hashing algorithm. 

Each cached response obey to a pydantic BaseModel containing some metadata for response validity (database version, the top-k results chunks and the user query). If the database version or top-k results number doesn't correspond to the cached data, the RAG will use the pipeline standard pipeline and replace the cached data with new valid data.

This cached feature help us to gain significant performance, about ~20% better response time.

## Chunking Strategy

This project use 2 different chunking strategy for MarkDown files and Python files.

### Mardown files

Mardown Files if well structured are easy to chunks, we can separate each part using the header contained in the file then separate those header by the paragraph contained in the Hearder Section. The paragraph are then chunked using an overlap to keep semantic between two chunks. The Markdown Chunker try to be sentence and token aware, avoiding to split mid-sentence or token in half. If the max_chunk_size is extremelly low splitting sentence/token is impossible to avoid then it will respect the chunk size by splitting the token or the sentence in half. This decision is made for purely experimentation with chunk size, the output for those case are expected to be false as the semantic within the chunks is shredded by extremely low size.

### Python files

Python files are chunked using another technique for demonstration. The algorithm choosed is based on the builtin python AST to improve semantic and python code chunking. each Class are chunked into Class part, respecting method definition and each functions defintion are dispatch into their respective chunks. If the max chunk size value is to low then it authorized token split and function/class definition splitting. Into each Chunks token list, the tokens "class", "function" are injected to improve chance to get the right type of chunks from the user request. ex: "which class contain the method to setup vllm ?". 

### Text files
Text files are more simple in this corpus most of them are just requirement files for running vllm corpus. The stategy used for them are simple chunking with a bit of overlapping between the chunks, and at the end, sourcing the chunks tokens with metadata.

## Retrieval method

Multiple retrieval method has been tested during the advancement of the project. We will list the mesured recall benchmarks of each with the time mesured using linux time command.

### BM25 + TF-IDF

The BM25 Algorithm (BM25 Okapi or Best Matching 25) is classification algorithm used for retrieved relevent textual data for a specific query. This algorithm is often used in search engines and in lexical search in RAG. 

**This algorithm combine:**
- **Term frequency:** more term is present inside a document, more this document can be relevant.
- **Inversed Term Frequency:** Give more weight to rare terms inside a batch of document, and penalize frequent words.
- **Length Normalization:** Compare the length of a document to the average length of all documents so it can balance smaller documents with bigger one.

This algorithm is good for fast classification and research but contains some drawbacks:
- Ignores the term order inside of a document.
- Cannot relevantly express the semantic of a document.

In this RAG most of to maximize the BM25 result most of the work is made during the chunking. The algorithm is very sensible to match between terms present in the user query and terms present into a chunk.

### Semantic Search

Semantic Search is a search method that find results based on the meaning context, and intent begind a query rather than matching exact keywords.
So with this definition we can see why it is a perfect fit in a RAG for the BM25 that hardly match the semantic of a document.


## Performance Analysis

### BM25 Method

#### Benchmarks

**document based questions:**

| questions nb | recall@1 | recall@3 | recall@5 | recall@10 | time |
|:------------:|:--------:|:--------:|:--------:|:---------:|:----:|
| 5 | 20% | 40% | 40% | 60 % | 31.09s |
| 10 | 30% | 40% | 50% | 60 % | 33.92s |
| 20 | 40% | 50% | 65% | 70 % | 49.94s |
| 50 | 42% | 58% | 72% | 78 % | 58.26s |
| 100 | 43% | 56% | 67% | 74 % | 88.77s |


**code based questions:**
| questions nb | recall@1 | recall@3 | recall@5 | recall@10 | time |
|:------------:|:--------:|:--------:|:--------:|:---------:|:----:|
| 5 | 20% | 20% | 40% | 60 % | 15.95s |
| 10 | 20% | 20% | 30% | 40 % | 19.47s |
| 20 | 35% | 40% | 45% | 50 % | 21.14s |
| 50 | 36% | 46% | 56% | 60 % | 59.41s |
| 99 | 33.3% | 45.5% | 54.5% | 60.6 % | 111.73s |


## Challenges faced

During the development of this project, multiple challenges where faced, in this section we will detail the most important one.

### Query response and Database access

The constraint of the subject was to retrieve all the document (chunks) for every 200 questions in less than 1min30. During the development of the project some observation occured around the retrieving of documents. Without caching, the each query could get around 1-4 seconds to retrieve the documents. This happened because of a architecture design issue, where the RAG was asking the Database for the needed tokens posting one query at the time. The access to the database and fetching the tokens could take around 2sec. This was a big time issue, for 100 questions it could take for the RAG 1min30+ to retrive the right document.

The solution was simple, when a query arrive and no cached response exist, we load the token posting corresponding at the query as usual, but for multiple query, the RAG create a set of tokens, batching all query. With this set we can retrieve all the tokens needed to answer all the query in one Database access, with this optimization we pass from 2min+ for the whole 200 questions to 29 seconds. 
The main bottleneck is still the tokens posting construction (around 5 to 10 sec), but the answer and chunks retrieving takes around 2 seconds for 200 queries.

# Resources
- [cAST Paper](https://arxiv.org/abs/2506.15655?utm_source=chatgpt.com): Research Paper by 'Yilin Zhan' for Code retrieval Strategy
- [Empirical Study](https://arxiv.org/abs/2605.04763?utm_source=chatgpt.com): Controlled Empirical Study by 'Xinjian Wu' teams from King's College London, about Chunking Strategy for Retrieval-Augmented Code Completion
- [RAG techniques Evaluation](https://arxiv.org/pdf/2407.01219): Research paper that compare different RAG techniques for Indexing/Ranking and Retrieving
- [LangChain LLM Application Deployment tutorial](https://apxml.com/courses/langchain-production-llm): LangChain tutorial for LLM deployment and has a special chapter for RAG deployment
- [Deep explanation of BM25](https://zilliz.com/learn/mastering-bm25-a-deep-dive-into-the-algorithm-and-application-in-milvus): Contain the whole BM25 details and explain each value and how we can fine tune them
