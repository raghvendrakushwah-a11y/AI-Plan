from fastapi import FastAPI, Request, Response
from pydantic import BaseModel
from Phase_one.embeddings import embed
from Phase_one.semanticSearch import cosine_similarity, euclidean_distance, dot_product
from logging import getLogger
import asyncio
import time

logger = getLogger()
app = FastAPI()

class TextInputSimilarity(BaseModel):
    text1: str
    text2: str

class TextInput(BaseModel):
    text : str

@app.post("/similarity")
def calculate_similarity(input: TextInputSimilarity):
    # Embed the texts
    embedding1 = list(embed(input.text1).data[0].embedding)
    embedding2 = list(embed(input.text2).data[0].embedding)

    # Calculate similarities
    cos_sim = cosine_similarity(embedding1, embedding2)
    eucl_dist = euclidean_distance(embedding1, embedding2)
    dot_prod = dot_product(embedding1, embedding2)

    return {
        "cosine_similarity": cos_sim,
        "euclidean_distance": eucl_dist,
        "dot_product": dot_prod
    }

@app.post('/embeddings/')
def calculate_embedding(input: TextInput):
    return embed(input.text).data[0].embedding

class InputSearch(BaseModel):
    docs : list
    query : str

@app.post('/search/')
def calculate_search(input : InputSearch):
    docs = input.docs
    query = input.query

    docs_embedded = map(lambda x : embed(x).data[0].embedding,docs)
    query_emedded = embed(query).data[0].embedding

    top_ranked = []
    for key, value in enumerate(docs_embedded):
        similarity = cosine_similarity(query_emedded,value)
        top_ranked.append({similarity : docs[key]})
    top_ranked = sorted(top_ranked, key=lambda x: list(x.keys())[0], reverse=True)
    return top_ranked

@app.middleware("http")
async def timeout_middleware(request: Request, call_next):
    try:
        return await asyncio.wait_for(call_next(request), timeout=3)
    except asyncio.TimeoutError:
        return Response(content="Service Timeout", status_code=504)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = time.perf_counter() - start_time
    logger.log(f"Request: {request.method} {request.url.path} | Time: {process_time:.4f}s")
    return response

@app.get("/test")
async def test_route():
    return {"status": "ok"}