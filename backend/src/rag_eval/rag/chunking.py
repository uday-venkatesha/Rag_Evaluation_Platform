"""
Cutting documents into smaller pieces ("chunks").

WHY CHUNK AT ALL?
-----------------
An embedding is ONE list of numbers for a WHOLE piece of text. If the text is long
and talks about several things, its embedding becomes a blurry "average" of all of
them, and it matches no single question very well. Smaller pieces give sharper
embeddings. But pieces that are too small lose context ("He was born there" - who? where?).

So chunk size is a trade-off, and that's exactly what we will MEASURE in Phase 6.

WHAT IS OVERLAP?
----------------
Neighbouring chunks share a few characters, so a sentence cut at a border
still appears whole in at least one chunk:

    text:     "The cat sat on the mat. It was a sunny day in Paris."
    chunk 0:  "The cat sat on the mat. It was"
    chunk 1:               "the mat. It was a sunny day in Paris."
                            ^^^^^^^^^^^^^^^ shared (the overlap)

We also never cut a word in half: chunk borders are moved to the nearest space.
"""


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Split `text` into chunks of at most `chunk_size` characters.
    Neighbouring chunks share about `chunk_overlap` characters.

    Example:
        chunk_text("one two three four five", chunk_size=10, chunk_overlap=4)
        -> ["one two", "two three", "three four", "four five"]
    """
    # Step 1: check the settings make sense.
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})"
        )

    # Step 2: tidy the whitespace. "a  \n b" -> "a b".
    # (Makes chunk lengths predictable and the text cleaner for the embedding model.)
    text = " ".join(text.split())
    if text == "":
        return []

    # Step 3: a short text is a single chunk.
    if len(text) <= chunk_size:
        return [text]

    # Step 4: slide a window along the text.
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Don't cut a word in half: move the end back to the last space in the window.
        if end < len(text):
            last_space = text.rfind(" ", start, end + 1)
            if last_space > start:
                end = last_space
            # (If there is no space at all - one giant "word" - we have to cut it.)

        chunks.append(text[start:end].strip())

        if end >= len(text):
            break  # we reached the end of the text

        # The next chunk starts `chunk_overlap` characters BEFORE this one ended...
        next_start = end - chunk_overlap
        # ...but at the beginning of a word, not in the middle of one:
        if text[next_start] == " ":
            next_start += 1  # we landed on a space: the word starts just after it
        while next_start > start and text[next_start - 1] != " ":
            next_start -= 1  # we landed inside a word: step back to its first letter

        # Safety: always move forward, otherwise the loop would never finish.
        if next_start <= start:
            next_start = end
        start = next_start

    # Remove any empty pieces (e.g. if the text ended with a space).
    return [chunk for chunk in chunks if chunk != ""]
