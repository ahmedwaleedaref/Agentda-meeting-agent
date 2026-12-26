# exp00 — zero_shot_ledger_pilot

**Question:** how far does the ledger writer get with instructions only, zero-shot? It is the starting point of this task's
experiments: exp02 is the same setup plus five worked examples, so the difference between them is what the examples add.
**Change:** from [exp02](../exp02_ledger_pilot/NOTE.md): `prompts/p2_prefix/examples/v001.md` removed from `ledger.prefix`. The
definitions of the three item types and the explanation of the operations stay, as in the standard zero-shot prompt.
**Expected (written before the run):** the examples show cases that are easy to get wrong: a requirement from outside, an idea
nobody takes up, a condition, a task without an answer. Without them we expect fewer valid items and no more gold items than
in exp02 (49 of 54 valid; 11 of 28 found). A difference of one or two items can be chance.
**Setup:** Qwen3.8-27B UD-Q4_K_XL GGUF (llama.cpp v1.1.1, Colab L4) · frame v001, no examples, all other prompt pieces v001 ·
judge — (scored later) · greedy · pilot · v1
**Runs:** predict `2026-12-25_2230_exp00_zero_shot_pilot_Qwen3.8-27B-UD-Q4_K_XL` · score — (waiting for the evaluator)

It was run after exp04; the number shows its place in the story, not the date.

**This run uses the ledger.** "Zero-shot" means only that the prompt has no worked examples. The run without a ledger is
[exp01](../exp01_no_ledger_pilot/NOTE.md). The experiment was first called `exp00_zero_shot_pilot`; the run folder keeps that
name, because runs are never edited.

## Result
Counts from `meta.json`, next to exp02:

| | exp00, ledger, zero-shot | exp02, ledger, with 5 examples |
|---|---|---|
| Items | 54 | 54 |
| … decisions / problems / action items | 35 / 11 / 8 | 35 / 11 / 8 |
| Operations (rejected) | 68 (4) | 68 (4) |
| Applied | 54 `new_item`, 6 `update`, 4 `link` | 54 `new_item`, 7 `update`, 3 `link` |
| Prompt / output tokens | 63,052 / 6,719 | 68,404 / 6,562 |

Read against the transcript by one reader (Claude), as in exp02. This is not a score.

| | exp00 | exp02 |
|---|---|---|
| Gold items found (in part), of 28 | 12 (4) | 11 (7) |
| … decisions, of 14 / problems, of 7 / action items, of 7 | 9 / 1 / 2 | 8 / 1 / 2 |
| Evidence recall on the items found | 13/39 (33%) | 15/30 (50%) |
| … on the 10 gold items both found | 11/28 (39%) | 13/28 (46%) |
| Topics recorded again by a later chunk (pairs) | 1 | 0 |
| Valid items | 48 of 54 | 49 of 54 |

**Gold items that differ:**
- Only found here: ES2011b scroll wheel (the question, then the decision, with a link) and IS1008b "all features now, or fewer
  first?" (P5 names both sides; exp02 asks only which features).
- Only found in exp02: ES2011b unclear requirements. The model wrote it here too, but the quote check rejected it.
- In part in exp02, missed here: IS1008b management's wishes unclear; nothing is proposed.

**The clearest difference is the wording of problems.** Without examples, 10 of 11 start with "The group needs to decide …" or "The
group discusses …" (22 words on average). With examples, all 11 are short questions such as "Whether to include …" (16 words).

**Rejected operations:** 4, all by the exact quote check, and all 4 quotes are real. The tolerant check of exp03 accepts them.

**Repeated topic:** ES2011b P4 and D12 both say that a scrolling disc replaces the number buttons. P4 is a decision written as a
problem.

**Not valid:** ES2011b P2 (questions one person lists in a talk), P4 (see above), D8 ("deferred", but the group drops the stand);
IS1008b D5 (one person's preference); TS3004b D7 (an idea left open), D11 ("why not?"). TS3004b D5 and D6 are valid, but still
give elderly users as the reason after the target group has changed. ES2011b D11 is valid for the power button, but still names the
number buttons that D12 replaces.

### Recall, precision and F1 per meeting
Counted by hand by one reader (Claude), not a score. The terms are explained in the [task README](../../README.md#results).

| | Item recall | Item precision | Item F1 | Evidence recall | Evidence precision | Evidence F1 |
|---|---|---|---|---|---|---|
| ES2011b | 7/12 (58%) | 7/19 (37%) | 45% | 6/12 (50%) | 6/19 (32%) | 39% |
| IS1008b | 2/8 (25%) | 2/16 (13%) | 17% | 3/11 (27%) | 3/4 (75%) | 40% |
| TS3004b | 3/8 (38%) | 3/19 (16%) | 22% | 4/16 (25%) | 4/15 (27%) | 26% |
| **All three** | 12/28 (43%) | 12/54 (22%) | 29% | 13/39 (33%) | 13/38 (34%) | 34% |

## Gold items by meeting
The annotators' own wording. The exp00 columns say what this run did; the others name the item that found the gold item, and are
empty where it was missed or found only in part. Item IDs start again in every run, so D5 in exp00 is not D5 in exp02.

**ES2011b**

| | Type | Gold item | exp00 | Our item | exp01 | exp02 | exp03 | exp04 |
|---|---|---|---|---|---|---|---|---|
| 1 | action item | All participants will fill out a questionnaire after the meeting. | found | A2 | A2 | A2 | A2 | A2 |
| 2 | action item | The Designers and the Marketing Expert will work on their individual presentations. | in part | A2 |  |  |  |  |
| 3 | decision | A locator device separate from the remote will be incorporated into the design, which will operate with radio signal. | found | D7 (also D3, D6) | D8 | D8 | D8 | D8 |
| 4 | decision | Speech recognition will not be used. | found | D5 | D6 | D6 | D6 | D6 |
| 5 | decision | The group decided that their target marketing group would be mostly teenagers and young professionals. | found | D4 | D5 | D5 | D5 | D5 |
| 6 | decision | There will not be a stand in which the remote is placed when not in use. | missed |  |  |  |  |  |
| 7 | decision | The group decided that the locator function eliminated the need for this component. | missed |  |  |  |  |  |
| 8 | decision | The locator function will not involve an LED indicator; the remote will simply emit a sound when located. | found | D9 |  | D10 | D10 |  |
| 9 | decision | The main interface will include a power button. | found | D11 | D12 | D12 | D12 | D12 |
| 10 | decision | The main interface will include a scroll wheel function in place of a number pad. | found | D12 | D13 |  |  | D13 |
| 11 | problem | Some of the group members had difficulties with their computers in opening their presentations. | missed |  |  |  |  |  |
| 12 | problem | The new requirements from the management regarding use with multiple devices were unclear. | missed |  |  | P4 | P4 | P4 |

**IS1008b**

| | Type | Gold item | exp00 | Our item | exp01 | exp02 | exp03 | exp04 |
|---|---|---|---|---|---|---|---|---|
| 1 | action item | The Industrial Designer will make a presentation on the components concept for the product. | missed |  |  |  |  |  |
| 2 | action item | The User Interface Designer will make a presentation on the user interface concept. | missed |  |  |  |  |  |
| 3 | action item | The Marketing Expert will present the marketing concept. | missed |  |  |  |  |  |
| 4 | action item | The Project Manager will research companies that can provide the Industrial Designer with help on integrating voice recognition into her design. | found | A2 | A2 | A2 | A3 | A3 |
| 5 | decision | The group will discuss which features to include in and eliminate from the final design of the product at the next meeting. | in part | A4 |  |  |  |  |
| 6 | decision | The remote will have a slim shape and a simple interface, include a locator function and voice recognition, and be made of a hard material. | in part | D5 |  |  |  |  |
| 7 | problem | The group was not sure whether to proceed in the design process with all of the desired functions and eliminate them later, or to eliminate some features before creating the design concept. | found | P5 |  |  |  |  |
| 8 | problem | There was a lack of sufficient information from the board on their expectations for the design of the remote, whether they expected a simple device or a more costly one with many features. | missed |  |  |  |  |  |

**TS3004b**

| | Type | Gold item | exp00 | Our item | exp01 | exp02 | exp03 | exp04 |
|---|---|---|---|---|---|---|---|---|
| 1 | action item | The Marketing Expert will prepare a report on trendwatching. | missed |  |  |  |  | A1 |
| 2 | decision | The remote will not feature speech recognition or an LCD screen. | found | D4 | D4 | D5 | D5 | D4 |
| 3 | decision | The remote will light up when a button is pressed, much like a mobile phone. | found | D15 | D20 | D17 | D17 | D14 |
| 4 | decision | Complicated features will be hidden from the more simple functions on the main interface. | in part | D2 | D28 |  |  |  |
| 5 | decision | The remote will feature teletext capabilities, and the teletext buttons will be included on the main interface. | found | D8 (also D16) | D29 | D10 | D10 | D15 |
| 6 | problem | There was a misunderstanding about the target user group that forced the group to reevaluate their decisions on several components once they received the correct information. | missed |  |  |  |  |  |
| 7 | problem | The new requirement that the remote was only to control television forced the group to change some of their initial design ideas. | missed |  |  |  |  |  |
| 8 | problem | The group did not reach a decision on how to ensure that the remote would recognize all brands of televisions. | missed |  |  |  |  |  |

## Items the model wrote
All 54 items of this run. An item without a gold number is not wrong: most are valid, but the annotators did not write them down.

**ES2011b**, 19 items

| ID | Type | Item | Gold item |
|---|---|---|---|
| P1 | problem | The group needs to decide on the target demographic for the remote control, as data shows a significant drop in willingness to pay for advanced features among users over 35. |  |
| P2 | problem | The group needs to determine the specific technical functions the remote must support, such as channel changing and compatibility with cable or VCR devices. |  |
| D1 | decision | Teletext functionality is removed from the remote's feature list, and the remote will be used exclusively for television without internet features. |  |
| D2 | decision | The remote's design will incorporate the corporate image with a silver body and yellow or gold accents. |  |
| D3 | decision | The remote will include a location finder function. | 3 |
| D4 | decision | The target demographic for the remote is teenagers and young professionals aged 19 to 35. | 5 |
| D5 | decision | Speech recognition will not be included in the remote due to budget constraints and implementation difficulties. | 4 |
| D6 | decision | The location finder function will use a radio signal rather than infrared to locate the remote. | 3 |
| D7 | decision | The location signal sender will be a separate component sold with the remote, which users can attach to their TV or wall. | 3 |
| D8 | decision | The design of a dedicated housing or mounting for the location signal sender is deferred. |  |
| D9 | decision | The location finder function will use an audible beep rather than a visual light to indicate the remote's position. | 8 |
| P3 | problem | The group needs to decide whether to include VCR control capabilities, given that VCR standards are not international. |  |
| D10 | decision | The remote will support DVD technology rather than VCR, aligning with the target demographic's preferences. |  |
| D11 | decision | The remote will include a dedicated power button and number buttons. | 9 |
| P4 | problem | The group has decided to replace individual number buttons with a scrolling disc interface for channel and volume control. |  |
| D12 | decision | The remote will use a scrolling disc interface similar to an iPod for channel and volume control. | 10 |
| A1 | action item | The Project Manager will check the project requirements regarding DVD compatibility and update the group at the next meeting. |  |
| P5 | problem | The group needs to determine how the scrolling disc interface will function when switching between TV and DVD modes, specifically how to map controls like channel selection to DVD track selection. |  |
| A2 | action item | All team members will finish their questionnaires and prepare new ideas based on the discussion for the next meeting. | 1, 2 (in part) |

**IS1008b**, 16 items

| ID | Type | Item | Gold item |
|---|---|---|---|
| D1 | decision | Teletext functionality will not be included in the new project design. |  |
| D2 | decision | The remote control will be designed to be used exclusively for the television. |  |
| D3 | decision | The new product must be used to establish the company's marketing and corporate image. |  |
| P1 | problem | The group discusses the viability of materials like plastic, steel, or titanium for the unbreakable remote. |  |
| D4 | decision | The project aims to generate at least 50 million Euros in revenue. |  |
| A1 | action item | The Project Manager will send an email with the project aim and budget details. |  |
| P2 | problem | The group considers adding speech recognition to the remote, noting high demand but concerns about usability and cost. |  |
| P3 | problem | The group discusses the technical challenge of distinguishing user speech from ambient television audio for the speech recognition feature. |  |
| A2 | action item | The Project Manager will coordinate with technical companies like Intel or IBM to obtain information on speech recognition technology. | 4 |
| A3 | action item | The Marketing Expert will provide sales projections for the project. |  |
| P4 | problem | The group discusses the usability problems of existing remote controls, such as having too many small, unclear buttons. |  |
| D5 | decision | The remote control design will be sleek and simple, with a minimum number of buttons and larger, strategically placed buttons for frequent functions. | 6 (in part) |
| P5 | problem | The group needs to decide which specific features to include in the remote, debating whether to start with all features and eliminate them later or focus only on desired ones. | 7 |
| A4 | action item | The group will determine the final list of features to include in the remote after the meeting. | 5 (in part) |
| A5 | action item | The Project Manager will send the minutes of the meeting to the team. |  |
| A6 | action item | All team members will upload their relevant information to the shared folder. |  |

**TS3004b**, 19 items

| ID | Type | Item | Gold item |
|---|---|---|---|
| D1 | decision | The product will be a TV remote control only, not a universal remote. |  |
| D2 | decision | The most frequently used buttons will be placed on the top of the remote. | 4 (in part) |
| D3 | decision | A button on the home station will trigger the remote control to beep to help locate it. |  |
| D4 | decision | The remote control will not include an LCD screen or speech recognition features. | 2 |
| D5 | decision | The remote control will use standardised methods and basic functions to keep it simple for elderly users. |  |
| D6 | decision | The buttons will be large and clearly labelled with icons or text to ensure clarity for elderly users. |  |
| P1 | problem | Whether to include a favourites button, given that elderly users may find it difficult to remember which button corresponds to which channel. |  |
| D7 | decision | The remote control will not include a favourites button. |  |
| D8 | decision | The remote control will not have a two-level design. | 5 |
| D9 | decision | The remote control will include a menu button and navigation arrows. |  |
| D10 | decision | The remote control will have a unique shape to stand out from standard designs. |  |
| D11 | decision | The remote control will be available in different colours and fonts. |  |
| D12 | decision | The indicator LED on the remote control will be red. |  |
| D13 | decision | The remote control will include a built-in recharger instead of using replaceable batteries. |  |
| D14 | decision | The remote control will use an automatic search function to configure itself for different television brands. |  |
| D15 | decision | The remote control will light up for twenty seconds when a button is pressed to indicate signal transmission. | 3 |
| D16 | decision | The remote control will include a teletext button. | 5 |
| D17 | decision | The product must target customers younger than forty and have a modern, flashy design. |  |
| D18 | decision | A see-through design will be offered as an optional feature for the remote control. |  |

## Conclusion
The expectation was wrong: without the examples the writer does about as well. One gold item more and one valid item fewer are
both within chance. It cites a little less of the gold evidence (11 against 13 of 28 lines on the items both found). So on the pilot we cannot show that the five examples help with **what** is found.

They do change **how** it is written: problems become short questions, like many of AMI's own. That may matter once a judge
compares descriptions, and it costs 8% more prompt tokens.

We keep the examples for now, because the other experiments and task E use them. Next: run both setups on dev when the evaluator
exists. If the examples do not help there either, remove them: a shorter prompt is the better one.
