# C4 - scores for the ten samples

An AI assistant (Claude) scored these on 2026-09-28 at the owner's request. The plan named a
person as the judge, so this is not an independent check. The samples are in
[c4_samples.md](c4_samples.md).

A backup commit (33b450a) erased this record on 2026-10-31. The calls and reasons below are
restored word for word from commit c99b518, which also has the original explanation in full.

**9 of 10** pass. The strictest reading also fails the two starred calls and gives **7 of 10**.
The pass mark was 7.

| # | Grammatical | On topic | Not looping | Counts |
|---|---|---|---|---|
| 1 | ✓ | ✓ | ✓ | ✓ |
| 2 | ✓ | ✓ | ✓ | ✓ |
| 3 | ✓ | ✓ | ✓ | ✓ |
| 4 | ✓ | ✓* | ✓ | ✓ |
| 5 | ✓ | ✓ | ✓ | ✓ |
| 6 | ✓* | ✓ | ✓ | ✓ |
| 7 | ✓ | ✓ | ✓ | ✓ |
| 8 | ✓ | ✓ | ✓ | ✓ |
| 9 | ✓ | ✓ | ✓ | ✓ |
| 10 | ✗ | ✓ | ✓ | ✗ |

| # | Why |
|---|---|
| 1 | Clean. Ends mid-sentence because of the 200-token cap, not the model. |
| 2 | Passes the criteria; weak as a story: a "Lily" appears from nowhere and the park becomes a store. |
| 3 | Clean. "a very happy match" is odd but grammatical. |
| 4 | *The **wind** says "I am scared". Absurd, but it does continue the prompt, and C4 says absurdity counts. Strict reading fails it on topic. |
| 5 | Clean. "The dog" repeats as a sentence opener, but that's two words, not a loop. |
| 6 | *"can I have a cookie for you?" parses but barely; Sara also drifts to "Sarah". Strict reading fails it on grammar. |
| 7 | Passes; "the old man" silently becomes "the driver". |
| 8 | Clean. |
| 9 | Passes; the key is forgotten after the first sentence. |
| 10 | **Fails grammar**: "flowers and birds that the birds had chirped" does not read as English. |
