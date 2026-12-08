"""WordPiece tokenization (BERT, Devlin et al. 2018, Section 3; Wu et al. 2016)."""


def wordpiece_tokenize(text, vocab, unk_token="[UNK]", max_word_length=100):
    """Split `text` into WordPiece tokens with greedy longest-match-first search.

    Args:
        text: str. Lowercased, then split on whitespace only (no punctuation splitting).
        vocab: dict[str, int]. Only membership matters; the ids are ignored.
            Word-initial pieces are stored bare ("un"), continuation pieces with "##" ("##aff").
        unk_token: str emitted in place of a word that cannot be tokenized.
        max_word_length: int. A word with more characters than this becomes one unk_token.

    Returns:
        list[str]: the pieces of every word, in order.
    """
    output = []
    for word in text.lower().split():
        # >>> TODO 1: Map a word longer than max_word_length to a single unk_token and move on to the next word.
        #     Rule: len(word) == max_word_length is still tokenized.
        if len(word) > max_word_length:
            output.append(unk_token)
            continue
        # <<< TODO 1

        pieces = []
        start = 0
        while start < len(word):
            # >>> TODO 2: Find the longest vocab piece that starts at character `start`.
            #     Output: piece (str, "##" + substring when start > 0, or None if nothing matches)
            #     and end (int, one past the last character the piece covers).
            end = len(word)
            piece = None
            while end > start:
                candidate = word[start:end] if start == 0 else "##" + word[start:end]
                if candidate in vocab:
                    piece = candidate
                    break
                end -= 1
            # <<< TODO 2

            # >>> TODO 3: If no piece matched, the whole word becomes a single unk_token.
            #     Rule: discard the pieces already found for this word, then stop searching it.
            if piece is None:
                pieces = [unk_token]
                break
            # <<< TODO 3

            pieces.append(piece)
            start = end
        output.extend(pieces)
    return output
