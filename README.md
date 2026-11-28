# 469-books

Attempts at building a new 469 language, starting from the bonelord books of Tibia.

469 is the language of the beholders (today's bonelords). It is written only in digits, with no
spaces or punctuation. The 70 books of the Hellgate Library, under Ab'Dendriel, are the only long
texts in it, and no one has shown a reading of them. This repository takes the other road: instead
of decoding 469, it tries to write more of it, books that read like the originals.

## books.json

One entry per book:

```json
{
  "id": 71,
  "title": "8533129200",
  "text": "1145145194856114519083045765...",
  "digits": 172,
  "origin": "generated",
  "based_on": ["9561513534", "5460036467"],
  "added": "2026-11-28"
}
```

- `origin: "hellgate"`: one of the 70 original books, text as on the
  [TibiaWiki Hellgate Library page](https://tibia.fandom.com/wiki/Hellgate_Library).
- `origin: "generated"`: a new book built from the originals. Each one follows the digit
  transitions of the base set, keeps its book lengths (35 to 294 digits) and, like the originals,
  sometimes repeats a whole block from another book. `based_on` lists the books it draws from.

## Status

The base set is added first, one book at a time, then the generated books follow.
