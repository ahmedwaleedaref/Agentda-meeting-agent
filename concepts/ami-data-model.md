# AMI data model

How AMI meetings and their gold items are stored, and how we read them.

## Meetings
- AMI meeting IDs are a series plus a session letter: `ES2004a`, `ES2004b`, … (sessions `a`–`d`).
- Scenario meetings (`ES`, `IS`, `TS`) are a 4-person design team (roles PM, ID, ME, UI) building a remote
  control. Our copy of the summary annotations covers only `ES`, `IS`, `TS` and 4 `IB` meetings; it has no
  `EN` or `IN` meetings at all — that is why EN2002 drops out of the test split.
- Speakers are letters `A`–`D`; the role is in each dialogue act's `attributes.role`.

## The chain: words → dialogue acts → abstractive summary → summlink

```
words            the transcript, word by word (referenced by startwordid / endwordid)
  ↓ grouped into
dialogue acts    one utterance each = our Utterance          dialogueActs.json
  ↓ annotators write a summary
abstractive      summary sentences, each with a type:        abstractive.json
                 abstract | actions | decisions | problems
  ↓ annotators link sentences to the acts that support them
summlink         sentence → list of supporting dialogue acts  summlink.json
```
`extractive.json` is the flat list of dialogue acts that appear in any link. We do not load it, but keep it
for later analysis of false-positive evidence.

## IDs
- Dialogue act: `<meeting>.<speaker>.dialog-act.<annotator>.<n>`, e.g. `ES2002a.B.dialog-act.dharshi.12`.
  `Utterance.id` keeps this ID unchanged; gold evidence uses the same IDs, so evidence compares as plain sets.
- Abstractive sentence: `<meeting>.<annotator>.s.<n>`, e.g. `ES2002a.rdhillon.s.14`.
- `Meeting.id` / `MeetingAnn.id` = the meeting ID, taken from the folder name `data/AMI/<meeting_id>/`.

## From AMI to our items
| AMI type | `MeetingAnn` field |
|----------|--------------------|
| `actions` | `action_items` |
| `decisions` | `decisions` |
| `problems` | `problems` |
| `abstract` (and `progress`) | skipped |

`desc` = the sentence text; `evidence` = IDs of its linked dialogue acts.

## Unlinked items
`summlink.json` **leaves out** sentences that have no links — there is no gap in the `s.N` numbering to see
it; only comparing with `abstractive.json` shows it (226 sentences over the corpus). So the loader reads items
from `abstractive.json` and evidence from `summlink.json`; an item with no links gets `evidence = []`.
It is still a gold item for item matching, but is left out of evidence scoring
(see [matching and metrics](matching-and-metrics.md)).

## Placeholder items
Some sentences are `*NA*`, `NA.` or `*NA*.`: the annotator's way of saying "no items of this type in this
meeting". They are not items and the loader drops them (counted as `placeholders_dropped`); kept, they would
be gold items no prediction can ever match.

## Numbers (from our copy of the data)
- Evidence per linked item: 1 to 51 dialogue acts, median 2.
- One dialogue act can support several items (4,013 acts are linked to more than one summary sentence).
- AMI test split (20 meetings): 30 action items, 94 decisions (11 unlinked), 46 problems (1 unlinked);
  5 placeholders dropped; 16,907 utterances.
