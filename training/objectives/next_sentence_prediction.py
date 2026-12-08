# Exercise generated from solutions/training/objectives/next_sentence_prediction.py by tools/make_exercise.py. Fill in the TODOs.
"""Next Sentence Prediction (NSP) pairs, BERT (Devlin et al., 2018), Section 3.1, Task #2.

Each pre-training example is a pair of sentences (A, B). Half the time B is the
sentence that really follows A in the same document (IsNext), half the time it is
a sentence from elsewhere in the corpus (NotNext). Sampling the pairs is random, so
it happens outside this function: the caller passes the chosen pairs in as
`pair_specs`, and this function looks the sentences up and labels each pair.
"""


def create_nsp_pairs(documents, pair_specs):
    """Look up and label NSP sentence pairs.

    Args:
        documents: list of documents; each document is a list of sentences in
            reading order. documents[d][s] is sentence s of document d.
        pair_specs: list of (doc_a, sent_a, doc_b, sent_b) tuples of non-negative
            ints. Each names sentence A as documents[doc_a][sent_a] and sentence B
            as documents[doc_b][sent_b].

    Returns:
        list of dicts, one per spec and in the same order, each with exactly the keys
        {"sentence_a", "sentence_b", "is_next"}. The sentences are returned as stored
        in `documents`. "is_next" is a Python int: 1 (IsNext) or 0 (NotNext).
    """
    pairs = []
    for doc_a, sent_a, doc_b, sent_b in pair_specs:
        # >>> TODO 1: Look up sentence A and sentence B named by this spec.
        #     documents[doc][sent] -> one sentence, returned as stored.
        raise NotImplementedError("TODO 1: Look up sentence A and sentence B named by this spec.")
        # <<< TODO 1

        # >>> TODO 2: Label the pair 1 if B is the sentence that directly follows A, else 0.
        #     IsNext requires doc_b == doc_a AND sent_b == sent_a + 1. Python int, not bool.
        raise NotImplementedError("TODO 2: Label the pair 1 if B is the sentence that directly follows A, else 0.")
        # <<< TODO 2

        pairs.append({"sentence_a": sentence_a, "sentence_b": sentence_b, "is_next": is_next})
    return pairs
