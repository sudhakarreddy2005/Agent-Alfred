
import re

import datasets
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from smolagents import Tool


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

BM25_TOP_K = 3
SEMANTIC_TOP_K = 3
FINAL_TOP_K = 1
RRF_K = 60


def normalise_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


class GuestInfoRetrieverTool(Tool):
    name = "guest_info_retriever"

    description = (
        "Search the guest database using exact name matching, "
        "BM25 lexical retrieval and semantic retrieval. "
        "Returns a structured object containing status and guest details. "
        "Use this tool for questions about guests, relationships and "
        "their descriptions. Do not search the web for guest records."
    )

    inputs = {
        "query": {
            "type": "string",
            "description": "The guest name or information to search for."
        }
    }

    output_type = "object"

    def __init__(self, docs):
        self.is_initialized = True
        self.docs = docs

        self.name_lookup = {}

        for index, doc in enumerate(docs):
            guest_name = doc.metadata["name"]
            self.name_lookup[normalise_text(guest_name)] = index

        self.bm25 = BM25Retriever.from_documents(docs)
        self.bm25.k = BM25_TOP_K

        print("\nLoading semantic embedding model...")

        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        self.document_embeddings = self.embedding_model.encode(
            [doc.page_content for doc in docs],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        print("Semantic embedding model loaded successfully.")

    def exact_name_search(self, query):
        normalised_query = normalise_text(query)

        if normalised_query in self.name_lookup:
            return [self.name_lookup[normalised_query]]

        matches = [
            (name, index)
            for name, index in self.name_lookup.items()
            if name and name in normalised_query
        ]

        if matches:
            matches.sort(
                key=lambda item: len(item[0]),
                reverse=True
            )
            return [matches[0][1]]

        return []

    def lexical_search(self, query):
        results = self.bm25.invoke(query)

        ranked_indices = []

        for result in results:
            for index, doc in enumerate(self.docs):
                if doc is result:
                    ranked_indices.append(index)
                    break

        return ranked_indices

    def semantic_search(self, query):
        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        similarities = np.dot(
            self.document_embeddings,
            query_embedding
        )

        ranked_indices = np.argsort(similarities)[::-1]

        return ranked_indices[:SEMANTIC_TOP_K].tolist()

    def reciprocal_rank_fusion(
        self,
        lexical_results,
        semantic_results
    ):
        scores = {}

        for rank, index in enumerate(lexical_results):
            scores[index] = scores.get(index, 0) + (
                1 / (RRF_K + rank + 1)
            )

        for rank, index in enumerate(semantic_results):
            scores[index] = scores.get(index, 0) + (
                1 / (RRF_K + rank + 1)
            )

        ranked_results = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [index for index, score in ranked_results]

    def get_guest_result(self, index):
        metadata = self.docs[index].metadata

        return {
            "status": "success",
            "guest": {
                "name": metadata["name"],
                "relation": metadata["relation"],
                "description": metadata["description"],
                "email": metadata["email"]
            }
        }

    def forward(self, query):
        if not query or not query.strip():
            return {
                "status": "error",
                "message": "Please provide a valid guest search query."
            }

        query = query.strip()

        # First, check for an exact guest name.
        exact_results = self.exact_name_search(query)

        if exact_results:
            return self.get_guest_result(exact_results[0])

        # Run lexical and semantic retrieval.
        lexical_results = self.lexical_search(query)
        semantic_results = self.semantic_search(query)

        # Combine both rankings using RRF.
        fused_results = self.reciprocal_rank_fusion(
            lexical_results,
            semantic_results
        )

        final_indices = fused_results[:FINAL_TOP_K]

        if not final_indices:
            return {
                "status": "not_found",
                "message": "No matching guest information found."
            }

        return self.get_guest_result(final_indices[0])


def load_guest_dataset():
    print("\nLoading guest dataset...")

    guest_dataset = datasets.load_dataset(
        "agents-course/unit3-invitees",
        split="train"
    )

    docs = []

    for guest in guest_dataset:
        docs.append(
            Document(
                page_content="\n".join([
                    f"Name: {guest['name']}",
                    f"Relation: {guest['relation']}",
                    f"Description: {guest['description']}",
                    f"Email: {guest['email']}"
                ]),
                metadata={
                    "name": guest["name"],
                    "relation": guest["relation"],
                    "description": guest["description"],
                    "email": guest["email"]
                }
            )
        )

    print(f"Loaded {len(docs)} guest records.")

    return GuestInfoRetrieverTool(docs)
