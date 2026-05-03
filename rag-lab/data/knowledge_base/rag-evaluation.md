# RAG Evaluation

RAG should be measured using retrieval and answer metrics.
A common retrieval metric is Recall@k, which checks if relevant documents appear in top-k results.

MRR (Mean Reciprocal Rank) rewards placing relevant documents early in rankings.
Higher MRR means users see useful evidence sooner.

Answer quality can also be evaluated with faithfulness and relevance.
Faithfulness asks if the answer is grounded in retrieved context.
Relevance checks if the answer addresses the question intent.

Running controlled experiments with fixed eval sets makes RAG improvements comparable.
