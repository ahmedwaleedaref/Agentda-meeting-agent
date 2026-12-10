# Agentda meeting agent

Extracts structured items from meeting transcripts — **action items**, **decisions** and
**problems** — each with a short description and the IDs of the utterances that support it,
and evaluates them against AMI gold annotations.

v0: one dataset (AMI, test split), one pipeline (`standard`: a single zero-shot LLM call over
the whole meeting), and an evaluator (LLM judge + greedy matching).

## Setup

TODO

## Data

TODO: `data/AMI/<meeting_id>/{dialogueActs,abstractive,extractive,summlink}.json`, built with
`scripts/prepare_ami.py`; test split in `splits/ami.json`.

## Run

TODO: `scripts/predict.py` then `scripts/score.py`.

## Run folder

TODO

## Tests

TODO
