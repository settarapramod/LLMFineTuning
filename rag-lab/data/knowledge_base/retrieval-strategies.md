# Retrieval Strategies

Dense retrieval uses vector similarity between query and chunk embeddings.
It captures semantic meaning but can miss exact keyword matches.

Lexical retrieval scores overlap of important terms.
It handles rare or exact terminology well.

Hybrid retrieval combines dense and lexical signals.
A weighted fusion often improves robustness across query types.

MMR (Maximal Marginal Relevance) reranking balances relevance and diversity.
It reduces redundant chunks so context windows contain complementary evidence.

Query expansion generates alternate forms of the user question.
It improves recall by retrieving documents that use different wording.
