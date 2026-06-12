from __future__ import annotations

import sys
from pathlib import Path

from azure.core.credentials import AzureKeyCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

if __name__ == "__main__" and "app" not in sys.modules:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from app.config import settings


def _vector_dimensions() -> int:
    return int(settings.azure_openai_embedding_dimensions or "1536")


def create_posts_index(client: SearchIndexClient) -> None:
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="postId", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="communitySlug", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="authorUserId", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="createdAt", type=SearchFieldDataType.String, filterable=True, sortable=True),
        SimpleField(name="replyCount", type=SearchFieldDataType.Int32, filterable=True),
        SearchableField(name="title", type=SearchFieldDataType.String),
        SearchableField(name="body", type=SearchFieldDataType.String),
        SearchField(
            name="contentVector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=_vector_dimensions(),
            vector_search_profile_name="hnsw-profile",
        ),
    ]

    index = SearchIndex(
        name=settings.azure_search_posts_index,
        fields=fields,
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
            profiles=[
                VectorSearchProfile(
                    name="hnsw-profile",
                    algorithm_configuration_name="hnsw",
                )
            ],
        ),
        semantic_search=SemanticSearch(
            configurations=[
                SemanticConfiguration(
                    name=settings.azure_search_semantic_configuration,
                    prioritized_fields=SemanticPrioritizedFields(
                        title_field=SemanticField(field_name="title"),
                        content_fields=[SemanticField(field_name="body")],
                    ),
                )
            ]
        ),
    )
    client.create_or_update_index(index)
    print(f"{settings.azure_search_posts_index} index created")


def create_member_profiles_index(client: SearchIndexClient) -> None:
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="userId", type=SearchFieldDataType.Int32, filterable=True),
        SearchableField(name="handle", type=SearchFieldDataType.String),
        SearchableField(name="recentPostTitles", type=SearchFieldDataType.String),
        SimpleField(name="postCount", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="lastActiveAt", type=SearchFieldDataType.String, filterable=True, sortable=True),
        SearchField(
            name="profileVector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=_vector_dimensions(),
            vector_search_profile_name="hnsw-profile",
        ),
    ]

    index = SearchIndex(
        name=settings.azure_search_members_index,
        fields=fields,
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
            profiles=[
                VectorSearchProfile(
                    name="hnsw-profile",
                    algorithm_configuration_name="hnsw",
                )
            ],
        ),
    )
    client.create_or_update_index(index)
    print(f"{settings.azure_search_members_index} index created")


def setup_indexes() -> None:
    if not settings.azure_search_endpoint:
        raise RuntimeError("AZURE_SEARCH_ENDPOINT is required to set up search indexes.")
    if not settings.azure_search_api_key:
        raise RuntimeError("AZURE_SEARCH_API_KEY is required to set up search indexes.")

    client = SearchIndexClient(
        endpoint=settings.azure_search_endpoint,
        credential=AzureKeyCredential(settings.azure_search_api_key),
    )
    create_posts_index(client)
    create_member_profiles_index(client)


if __name__ == "__main__":
    setup_indexes()
